import os
import chainlit as cl
from agents import Agent, RunConfig, AsyncOpenAI, OpenAIChatCompletionsModel, Runner
from dotenv import load_dotenv, find_dotenv
import logging
from typing import List, Dict, Any
import asyncio
import time

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv(find_dotenv())

# Configuration
MAX_HISTORY_LENGTH = 30  # Maximum conversation history to maintain
MAX_RETRIES = 3  # Maximum retry attempts for API calls
TYPING_DELAY = 0.03  # Delay between characters (seconds) for typing effect
CHUNK_SIZE = 3  # Number of characters to add at once

def validate_environment():
    """Validate required environment variables"""
    gemini_api_key = os.getenv("GEMINI_API_KEY")
    if not gemini_api_key:
        raise ValueError("❌ GEMINI_API_KEY environment variable is required")
    if len(gemini_api_key) < 10:
        raise ValueError("❌ GEMINI_API_KEY seems invalid (too short)")
    return gemini_api_key

def create_provider_and_model():
    """Create provider and model instances with error handling"""
    try:
        gemini_api_key = validate_environment()
        
        # Step 1: Provider
        provider = AsyncOpenAI(
            api_key=gemini_api_key,
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
            timeout=30.0  # Add timeout
        )
        
        # Step 2: Model
        model = OpenAIChatCompletionsModel(
            model="gemini-2.0-flash",
            openai_client=provider
        )
        
        return provider, model
        
    except Exception as e:
        logger.error(f"Failed to create provider/model: {str(e)}")
        raise

# Initialize provider and model
provider, model = create_provider_and_model()

# Step 3: Config
run_config = RunConfig(
    model=model,
    model_provider=provider,
    tracing_disabled=True
)

# Step 4: Agent with improved instructions
agent = Agent(
    instructions=(
        "You are a highly intelligent and helpful AI assistant. Your capabilities include:\n"
        "• Answering questions across all domains (science, technology, culture, etc.)\n"
        "• Providing clear, accurate, and well-structured explanations\n"
        "• Suggesting relevant resources and next steps\n"
        "• Adapting your communication style to the user's needs\n"
        "• Using conversation context to provide relevant responses\n\n"
        "Guidelines:\n"
        "- Be concise yet comprehensive\n"
        "- Ask clarifying questions when needed\n"
        "- Respond in the user's preferred language\n"
        "- Build upon previous conversation naturally\n"
        "- Always aim to be helpful, accurate, and engaging\n"
        "- If uncertain about something, acknowledge it honestly"
    ),
    name="Smart Assistant",
)

def manage_conversation_history(history: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Manage conversation history to prevent context overflow"""
    if len(history) > MAX_HISTORY_LENGTH:
        # Keep recent messages and maintain conversation flow
        return history[-MAX_HISTORY_LENGTH:]
    return history

async def simulate_typing_effect(message_placeholder: cl.Message, full_text: str):
    """Simulate ChatGPT-like typing effect"""
    current_text = ""
    words = full_text.split()
    
    for i, word in enumerate(words):
        current_text += word
        
        # Add space after word (except for last word)
        if i < len(words) - 1:
            current_text += " "
        
        # Update message with current text
        message_placeholder.content = current_text
        await message_placeholder.update()
        
        # Small delay to simulate typing
        await asyncio.sleep(TYPING_DELAY)
    
    return current_text

async def get_ai_response_stream(history: List[Dict[str, Any]], message_placeholder: cl.Message, retry_count: int = 0):
    """Get AI response with ChatGPT-like streaming effect"""
    try:
        # Get the full response first
        result = await Runner.run(
            agent,
            input=history,
            run_config=run_config
        )
        
        full_response = result.final_output
        
        # Now simulate the typing effect
        await simulate_typing_effect(message_placeholder, full_response)
        
        return full_response
        
    except Exception as e:
        logger.error(f"AI streaming response error (attempt {retry_count + 1}): {str(e)}")
        
        if retry_count < MAX_RETRIES:
            await asyncio.sleep(2 ** retry_count)  # Exponential backoff
            return await get_ai_response_stream(history, message_placeholder, retry_count + 1)
        else:
            raise Exception(f"Failed to get AI response after {MAX_RETRIES} attempts: {str(e)}")

async def get_ai_response_real_stream(history: List[Dict[str, Any]], message_placeholder: cl.Message, retry_count: int = 0):
    """Real streaming if Runner supports it"""
    try:
        response_content = ""
        
        # Check if Runner has streaming capability
        if hasattr(Runner, 'run_stream'):
            async for chunk in Runner.run_stream(
                agent,
                input=history,
                run_config=run_config
            ):
                if hasattr(chunk, 'delta') and chunk.delta:
                    response_content += chunk.delta
                    message_placeholder.content = response_content
                    await message_placeholder.update()
                    await asyncio.sleep(0.01)  # Small delay for smooth effect
        else:
            # Fallback to simulated typing
            return await get_ai_response_stream(history, message_placeholder, retry_count)
        
        return response_content
        
    except Exception as e:
        logger.error(f"Real streaming error: {str(e)}")
        # Fallback to simulated typing
        return await get_ai_response_stream(history, message_placeholder, retry_count)

async def get_ai_response_fallback(history: List[Dict[str, Any]], retry_count: int = 0) -> str:
    """Fallback non-streaming AI response"""
    try:
        result = await Runner.run(
            agent,
            input=history,
            run_config=run_config
        )
        return result.final_output
        
    except Exception as e:
        logger.error(f"AI fallback response error (attempt {retry_count + 1}): {str(e)}")
        
        if retry_count < MAX_RETRIES:
            await asyncio.sleep(2 ** retry_count)  # Exponential backoff
            return await get_ai_response_fallback(history, retry_count + 1)
        else:
            raise Exception(f"Failed to get AI response after {MAX_RETRIES} attempts: {str(e)}")

@cl.on_chat_start
async def handle_chat_start():
    """Initialize chat session"""
    try:
        # Initialize session
        cl.user_session.set("history", [])
        cl.user_session.set("message_count", 0)
        
        # Send welcome message
        welcome_message = (
            "👋 **Welcome to Smart Assistant!**\n\n"
            "I can help you with:\n"
            "• Answering questions\n"
            "• Providing information and explanations\n"
            "• Solving problems\n"
            "• Discussing any topic\n\n"
            "What would you like to know?"
        )
        
        await cl.Message(content=welcome_message).send()
        logger.info("New chat session started successfully")
        
    except Exception as e:
        logger.error(f"Error in chat start: {str(e)}")
        await cl.Message(
            content="Sorry, there was an issue starting the session. Please try again."
        ).send()

@cl.on_message
async def handle_message(message: cl.Message):
    """Handle incoming messages with comprehensive error handling"""
    try:
        # Get session data
        history = cl.user_session.get("history", [])
        message_count = cl.user_session.get("message_count", 0)
        
        # Validate message
        if not message.content or len(message.content.strip()) == 0:
            await cl.Message(content="Please enter a question or message.").send()
            return
        
        # Add user message to history
        history.append({"role": "user", "content": message.content})
        
        # Manage history length
        history = manage_conversation_history(history)
        
        # Log interaction
        logger.info(f"User message #{message_count + 1}: {message.content[:100]}...")
        
        # Create placeholder message for streaming
        response_message = cl.Message(content="🤔 Thinking...")
        await response_message.send()
        
        try:
            # Try real streaming first, then fallback to simulated
            try:
                ai_response = await get_ai_response_real_stream(history, response_message)
                logger.info(f"Assistant response #{message_count + 1}: Real streaming success")
                
            except Exception as stream_error:
                logger.warning(f"Real streaming failed, using simulated typing: {str(stream_error)}")
                
                # Use simulated typing effect
                response_message.content = "🤔 Processing..."
                await response_message.update()
                
                ai_response = await get_ai_response_stream(history, response_message)
                logger.info(f"Assistant response #{message_count + 1}: Simulated typing success")
            
            # Add response to history
            history.append({"role": "assistant", "content": ai_response})
            
            # Update session
            cl.user_session.set("history", history)
            cl.user_session.set("message_count", message_count + 1)
            
        except Exception as api_error:
            logger.error(f"API Error: {str(api_error)}")
            
            error_message = (
                "😔 Sorry, I couldn't process your request.\n\n"
                "Possible reasons:\n"
                "• Internet connection issue\n"
                "• Temporary API problem\n"
                "• High server load\n\n"
                "Please try again."
            )
            
            response_message.content = error_message
            await response_message.update()
            
    except Exception as e:
        logger.error(f"Critical error in message handling: {str(e)}")
        await cl.Message(
            content="😟 Technical issue detected. Please refresh the page and try again."
        ).send()

@cl.on_chat_resume
async def handle_chat_resume():
    """Handle chat session resumption"""
    try:
        history = cl.user_session.get("history", [])
        message_count = cl.user_session.get("message_count", 0)
        
        if history and message_count > 0:
            resume_message = (
                f"🔄 **Session Resumed**\n\n"
                f"I remember our previous conversation ({message_count} messages).\n"
                "Would you like to continue our discussion?"
            )
            await cl.Message(content=resume_message).send()
        else:
            await handle_chat_start()
            
        logger.info(f"Chat session resumed with {message_count} messages")
        
    except Exception as e:
        logger.error(f"Error in chat resume: {str(e)}")
        await handle_chat_start()

@cl.action_callback("clear_history")
async def clear_history():
    """Clear conversation history"""
    try:
        cl.user_session.set("history", [])
        cl.user_session.set("message_count", 0)
        
        await cl.Message(
            content="🗑️ **History Cleared**\n\nLet's start a fresh conversation!"
        ).send()
        
        logger.info("Conversation history cleared")
        
    except Exception as e:
        logger.error(f"Error clearing history: {str(e)}")
        await cl.Message(content="Error clearing history.").send()

@cl.action_callback("show_stats")
async def show_stats():
    """Show conversation statistics"""
    try:
        history = cl.user_session.get("history", [])
        message_count = cl.user_session.get("message_count", 0)
        
        user_messages = len([msg for msg in history if msg.get("role") == "user"])
        ai_messages = len([msg for msg in history if msg.get("role") == "assistant"])
        
        stats_message = (
            f"📊 **Conversation Statistics**\n\n"
            f"• Total messages: {message_count}\n"
            f"• Your messages: {user_messages}\n"
            f"• AI responses: {ai_messages}\n"
            f"• Stored in memory: {len(history)} messages"
        )
        
        await cl.Message(content=stats_message).send()
        
    except Exception as e:
        logger.error(f"Error showing stats: {str(e)}")
        await cl.Message(content="Error displaying statistics.").send()

# Health check function with streaming support
async def health_check():
    """Check if the AI service is working"""
    try:
        test_history = [{"role": "user", "content": "Hello"}]
        
        # Try streaming first
        try:
            test_message = cl.Message(content="")
            await get_ai_response_real_stream(test_history, test_message)
            return True
        except:
            # Fallback to simulated typing
            test_message = cl.Message(content="")
            await get_ai_response_stream(test_history, test_message)
            return True
            
    except Exception as e:
        logger.error(f"Health check failed: {str(e)}")
        return False

if __name__ == "__main__":
    print("🚀 Chainlit AI Assistant with ChatGPT-like Streaming")
    print("📝 Run command: chainlit run app.py")
    print("🔧 Make sure GEMINI_API_KEY is set in .env file")
    print("⚡ Features: Real-time word-by-word response generation")
    print("🎯 Experience: ChatGPT-like typing effect")