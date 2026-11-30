import os
from unittest import case
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langfuse import get_client
from openai import OpenAI
import dotenv
from tdapp.core.state import UserRecipeIntent, WorkflowState
from langgraph.graph import MessagesState
from langgraph.types import interrupt


# try:
#     from .state import UserIntent
# except ImportError:
#     from state import UserIntent

dotenv.load_dotenv(override=True)

INTENT_CRITERIA = [
    {
        "value": "recipe_lookup",
        "description": (
            "User wants a new recipe recommendation based on a dish name, "
            "cuisine, available ingredients, or meal/occasion idea."
        ),
    },
    {
        "value": "culinary_assistance",
        "description": (
            "User wants to modify a previously suggested recipe (servings, "
            "spice level, ingredient swaps) OR asks a general cooking "
            "technique, timing, or substitution question."
        ),
    },
    {
        "value": "out_of_scope",
        "description": (
            "Request is unrelated to recipes or cooking (e.g., store hours, "
            "returns, billing, coding, general chit-chat)."
        ),
    }
]

CONFIDENCE_THRESHOLD = 0.6  # Threshold for determining if a recipe is needed based on probability         

class PromptHandler():

    def __init__(self, stream_callback=None) -> None:
        self.stream_callback = stream_callback

        self.chatClient = ChatOpenAI(
            base_url=os.environ.get("OPENROUTER_BASE_URL"),
            api_key=os.environ.get("OPENROUTER_API_KEY"),
            model="openai/gpt-6-luna"
        )
        self.structuredClient = self.chatClient.with_structured_output(schema=UserRecipeIntent)
        self.decisionClient = OpenAI()
        self.langfuse = get_client()
        self.deployed_model = os.environ.get("DEPLOYMENT_NAME")

    
    def GetUserIntent(self, messages: list[BaseMessage]) -> dict:
        # get last user message
        user_message = next(
            msg.content
            for msg in reversed(messages)
            if isinstance(msg, HumanMessage)
        )
        print(f"User prompt received: {user_message}")

        # The Decisions API is not a LangChain model, so record it explicitly.
        with self.langfuse.start_as_current_observation(
            name="classify-user-intent",
            as_type="generation",
            model=self.deployed_model,
            input=user_message,
        ) as generation:
            decision = self.decisionClient.decisions.create(
                model=self.deployed_model,
                input=user_message,
                questions=[
                    {
                        "type": "predicate",
                        "name": "is_human_agent_needed",
                        "instructions": "Is the user looking for a human agent assistance?"
                    },
                    {
                        "type": "choice",
                        "name": "routing_category",
                        "instructions": "What is the category of the user's request?",
                        "choices": INTENT_CRITERIA
                    },
                    {
                        "type": "choice",
                        "name": "emotional_level",
                        "instructions": "What is the user's emotional level?",
                        "choices": [
                            {"value": "Happy", "description": "The user is feeling happy."},
                            {"value": "Sad", "description": "The user is feeling sad."},
                            {"value": "Angry", "description": "The user is feeling angry."},
                            {"value": "Neutral", "description": "The user is feeling neutral."}
                        ]
                    }
                ]
            )

            answers_dict = {answer.name: answer for answer in decision.answers}

            routing_answer = answers_dict.get("routing_category")
            routing_choice = getattr(routing_answer, "choice", None)
            routing_category = (
                routing_choice
                if routing_choice in {"recipe_lookup", "culinary_assistance", "out_of_scope"}
                else "out_of_scope"
            )

            human_agent_answer = answers_dict.get("is_human_agent_needed")
            human_agent_probability = getattr(human_agent_answer, "probability", 0.0) or 0.0

            emotional_answer = answers_dict.get("emotional_level")
            emotional_level = getattr(emotional_answer, "choice", None) or "Neutral"

            intent = {
                "routing_category": routing_category,
                "is_human_agent_needed": human_agent_probability > CONFIDENCE_THRESHOLD,
                "emotional_level": emotional_level,
            }
            generation.update(output=intent)

        print(f"\nDecision: {decision.answers} for user message: '{user_message}'")
        return intent


    def handle_human_agent(self, messages: list[BaseMessage]) -> dict:
        # Placeholder for handling human agent requests        
        print(f"\nHandling human agent request: {messages[-1].content}")
        human_agent_response = interrupt(
            {
                "reason": "User requested human agent assistance.",
                "user_message": messages[-1].content
            }
        )

        return {"messages": [*messages, AIMessage(content=human_agent_response, response_metadata={"sender": "human_agent"})]}


    def handle_message(self, state: WorkflowState) -> WorkflowState:
        # Placeholder for handling user messages
        user_messages=[
            msg for msg in state['messages_state']['messages']
            if isinstance(msg, HumanMessage)
        ]
        print(f"\nUser messages: {user_messages}")

        match state.get('routing_category'):
            case "recipe_lookup":
                response = self.extractUserRecipeIntentFromMessages(user_messages)
                state['userRecipeIntent'] = response
            case "culinary_assistance":
                instruction = (
                    "You are a helpful culinary assistant. Answer recipe and cooking questions "
                    "directly, using prior conversation context when relevant. For requests to "
                    "modify a suggested recipe, explain the changes and update quantities or "
                    "steps when possible. For cooking techniques, timing, substitutions, or "
                    "troubleshooting, give concise, practical guidance. Do not suggest a new "
                    "recipe unless the user asks for one. Ask one focused clarifying question "
                    "when essential details are missing."
                )
                response = self.generateSimpleChatResponse(
                    instruction, state['messages_state']['messages']
                )
                # Append the assistant message to the messages
                state['messages_state']['messages'] = [*state['messages_state']['messages'], AIMessage(content=response.content)]
            case "out_of_scope":
                instruction = "You are a helpful recipe assistant. Politely decline requests unrelated \
                        to recipes and briefly say you can help with recipe suggestions."
                response = self.generateSimpleChatResponse(
                    instruction, [user_messages[-1]]
                )
                # Append the assistant message to the messages
                state['messages_state']['messages'] = [*state['messages_state']['messages'], AIMessage(content=response.content)]
            case _:
                # Unknown routing must not fall through with an unbound response.
                state['routing_category'] = "out_of_scope"
                instruction = "You are a helpful recipe assistant. Politely decline requests unrelated \
                        to recipes and briefly say you can help with recipe suggestions."
                latest_user_message = user_messages[-1] if user_messages else HumanMessage(content="")
                response = self.generateSimpleChatResponse(
                    instruction, [latest_user_message]
                )
                state['messages_state']['messages'] = [*state['messages_state']['messages'], AIMessage(content=response.content)]

        print(f"\nAssistant response: {response}")
        return state


    def generateSimpleChatResponse(self, instruction: str, messages: list[BaseMessage]) -> BaseMessage:
        # Placeholder for generating simple chat response
        input_messages = [SystemMessage(content=instruction), *messages]
        if self.stream_callback:
            response_parts = []
            for chunk in self.chatClient.stream(input=input_messages):
                content = chunk.content
                if isinstance(content, str):
                    text = content
                else:
                    text = "".join(
                        block.get("text", "")
                        for block in content
                        if isinstance(block, dict) and isinstance(block.get("text"), str)
                    )
                if text:
                    response_parts.append(text)
                    self.stream_callback(text)
            return AIMessage(content="".join(response_parts))

        return self.chatClient.invoke(
            input=input_messages
        )
            

    def extractUserRecipeIntentFromMessages(self, messages: list[BaseMessage]):
        extraction_prompt = """
        You are a data extraction assistant who can assist with extracting structured recipe-related information from user's requests.
        Interpret the latest user request as the current request. Use earlier user requests only to resolve references or supply relevant
        recipe context. If the latest request changes or contradicts an earlier request, follow the latest request.
        """
        user_request_history = "\n".join([f"Request {i}: {msg.content}" for i, msg in enumerate(messages, start=1)])
        print(f"\nUser request history: \n{user_request_history}")

        return self.structuredClient.invoke(
            input=[
                SystemMessage(content=extraction_prompt),
                HumanMessage(content=user_request_history)
            ]
        )
        return self.chatClient.invoke(
            input=[
                SystemMessage(content=extraction_prompt),
                HumanMessage(content=user_request_history)
            ],
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "recipe_extraction",
                    "strict": True,
                    "schema": UserRecipeIntent.model_json_schema()
                }
            }
        )



if __name__ == "__main__":
    prompt_instance = PromptHandler()
    state={
            "messages_state": MessagesState(
                messages=[
                    # HumanMessage(content="I am at Store 21 and I have tomatoes, ground beef, and onions. I am thinking of making some Mediteranean dish."),
                    # HumanMessage(content="I like to play games"),
                    HumanMessage(content="I want to make an american dessert"),
                ]
            ),
            # "routing_category": "recipe_lookup"
        }
    

    # Example usage for GetUserIntent
    # --------------------------------
    response = prompt_instance.GetUserIntent(state["messages_state"]['messages'])
    print(f"\nGet User Intent Response: {response}")

    
    # Example usage for handle_message
    # --------------------------------
    response = prompt_instance.handle_message(
        state=state
    )
    print(f"\nHandle Message Response: {response}")


    # # Example usage to get Structured User Intent from prompt message
    #----------------------------------------------------------------
    response = prompt_instance.extractUserRecipeIntentFromMessages(
        messages=state["messages_state"]['messages']
    )
    print (f"\nExtracted User Recipe Intent: {response}")

    # # Example usage to get decisions AI response
    # #------------------------------------------
    # response = prompt_instance.IsRecipeWarranted(messages_state=state["messages_state"])
    # print(response)

    # Example usage to get custom recipes
    # -----------------------------------
    # recipes = prompt_instance.get_custom_recipes(response)
    # print(recipes)

# run this file as python3 -m tdapp.core.prompt_handler