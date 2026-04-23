import base64
from collections.abc import AsyncGenerator
import logging
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal, TypedDict
from uuid import uuid4

import gradio as gr
from openai import AsyncOpenAI, AsyncStream
from openai.types.chat import (
    ChatCompletion,
    ChatCompletionAssistantMessageParam,
    ChatCompletionAudioParam,
    ChatCompletionChunk,
    ChatCompletionContentPartInputAudioParam,
    ChatCompletionContentPartParam,
    ChatCompletionContentPartTextParam,
    ChatCompletionMessageParam,
    ChatCompletionUserMessageParam,
)
from openai.types.chat.chat_completion_assistant_message_param import Audio
from openai.types.chat.chat_completion_content_part_input_audio_param import InputAudio
from pydantic import BaseModel

from speaches.audio import convert_audio_format
from speaches.config import Config
from speaches.ui.utils import openai_client_from_gradio_req

# Resources:
# - https://www.gradio.app/guides/creating-a-chatbot-fast
#   - https://www.gradio.app/guides/creating-a-chatbot-fast#multimodal-chat-interface
# - https://www.gradio.app/docs/gradio/chatinterface
# - https://www.gradio.app/docs/gradio/audio
# - https://www.gradio.app/guides/conversational-chatbot
# - https://www.gradio.app/guides/conversational-chatbot

logger = logging.getLogger(__name__)


type Modality = Literal["text", "audio"]

OUTPUT_AUDIO_SAMPLE_RATE = 24000  # FIXME: there's got to be a better way to handle this


class GradioMessage(TypedDict):
    text: str
    files: list[str]


class VoiceChatState(BaseModel):
    openai_messages: list[ChatCompletionMessageParam] = []


def gradio_message_to_openai_message(gradio_message: GradioMessage) -> ChatCompletionMessageParam:
    content: list[ChatCompletionContentPartParam] = []

    # openai_messages: list[ChatCompletionMessageParam] = []
    if len(gradio_message["text"]) > 0:
        content.append(ChatCompletionContentPartTextParam(text=gradio_message["text"], type="text"))

    for file_path in gradio_message["files"]:
        if not file_path:
            msg = "No audio file provided in gradio_message_to_openai_message (audio_chat.py). Please record or upload audio."
            raise ValueError(msg)
        content.append(
            ChatCompletionContentPartInputAudioParam(
                input_audio=InputAudio(
                    data=base64.b64encode(Path(file_path).read_bytes()).decode("utf-8"), format="wav"
                ),
                type="input_audio",
            )
        )

    openai_message = ChatCompletionUserMessageParam(content=content, role="user")
    return openai_message


def handle_text_reply(chat_completion: ChatCompletion, state: VoiceChatState) -> gr.ChatMessage:
    choice = chat_completion.choices[0]
    assert choice.message.content is not None
    text_chat_message = gr.ChatMessage(role="assistant", content=choice.message.content)
    state.openai_messages.append(
        ChatCompletionAssistantMessageParam(
            role="assistant",
            content=choice.message.content,
        )
    )
    return text_chat_message


def handle_text_audio_reply(chat_completion: ChatCompletion, state: VoiceChatState) -> list[gr.ChatMessage]:
    choice = chat_completion.choices[0]
    assert choice.message.audio is not None

    # Decode audio data
    audio_bytes = base64.b64decode(choice.message.audio.data)

    # Create a temporary file for the audio
    with NamedTemporaryFile(suffix=".wav", delete=False) as tmp_file:
        tmp_file.write(audio_bytes)
        tmp_file_path = Path(tmp_file.name)

    text_chat_message = gr.ChatMessage(role="assistant", content=choice.message.audio.transcript)

    # Return an Audio component that will show a player
    # Note: Gradio's ChatMessage doesn't support autoplay, but this shows a clean audio player
    audio_chat_message = gr.ChatMessage(
        role="assistant",
        content=gr.Audio(value=str(tmp_file_path), label="Audio Response", autoplay=True)
    )

    state.openai_messages.append(
        ChatCompletionAssistantMessageParam(
            role="assistant",
            audio=Audio(id=choice.message.audio.id),
        )
    )
    return [text_chat_message, audio_chat_message]


async def handle_text_stream_reply(
    chat_completion_chunk_stream: AsyncStream[ChatCompletionChunk], state: VoiceChatState
) -> AsyncGenerator[gr.ChatMessage]:
    text_chat_message = gr.ChatMessage(role="assistant", content="")
    assert isinstance(text_chat_message.content, str)

    async for chat_completion_chunk in chat_completion_chunk_stream:
        assert len(chat_completion_chunk.choices) == 1, "Multiple choices (`n` > 1) are not supported"
        choice = chat_completion_chunk.choices[0]
        if choice.delta.content is not None:
            text_chat_message.content += choice.delta.content
            yield text_chat_message

    state.openai_messages.append(
        ChatCompletionAssistantMessageParam(role="assistant", content=text_chat_message.content)
    )


async def create_text_audio_stream_reply(
    chat_completion_chunk_stream: AsyncStream[ChatCompletionChunk], state: VoiceChatState
) -> AsyncGenerator[list[gr.ChatMessage]]:
    text_chat_message = gr.ChatMessage(role="assistant", content="")
    assert isinstance(text_chat_message.content, str)

    audio_id: str | None = None
    full_audio_data_bytes = b""

    async for chat_completion_chunk in chat_completion_chunk_stream:
        choice = chat_completion_chunk.choices[0]
        # delta.audio can be None, {}, or a dict with transcript/data
        audio_val = getattr(choice.delta, "audio", None)
        if audio_val is None:
            audio_dict: dict = {}
        elif isinstance(audio_val, dict):
            audio_dict = audio_val
        else:
            logger.warning(f"Unexpected audio type: {type(audio_val)}, value: {audio_val}")
            audio_dict = {}

        if id_ := audio_dict.get("id"):
            assert isinstance(id_, str)
            audio_id = id_

        transcript = audio_dict.get("transcript")
        audio_data = audio_dict.get("data")

        # NOTE: OpenAI streams transcript and audio data separately.
        # LM Studio may not follow this exact format.
        if transcript is not None:
            assert isinstance(transcript, str)
            text_chat_message.content += transcript
            yield [text_chat_message]
        elif audio_data is not None:
            logger.debug(f"Received audio data: {len(audio_data)} bytes")
            assert isinstance(audio_data, str)
            audio_data_bytes = base64.b64decode(audio_data)
            logger.debug(f"Received audio data: {len(audio_data_bytes)} bytes after decode")
            full_audio_data_bytes += audio_data_bytes
        else:
            # Empty audio dict is normal for some chunks (e.g., initial/final chunks)
            if audio_dict:
                logger.debug(f"Audio chunk with no transcript/data: {audio_dict}")

    # Handle cases where audio_id might not be available (e.g., LM Studio doesn't return it)
    if audio_id is None:
        logger.warning("No audio_id found in stream chunks, using generated ID")
        audio_id = "audio_" + str(uuid4())

    converted_audio_data_bytes = convert_audio_format(full_audio_data_bytes, OUTPUT_AUDIO_SAMPLE_RATE, "wav")

    with NamedTemporaryFile(suffix=".wav", delete=False) as tmp_file:
        tmp_file.write(converted_audio_data_bytes)

    yield [text_chat_message, gr.ChatMessage(role="assistant", content=gr.FileData(path=tmp_file.name))]

    state.openai_messages.append(
        ChatCompletionAssistantMessageParam(
            role="assistant",
            audio=Audio(id=audio_id),
        )
    )


# NOTE: another option would have been to use `gr.load_chat` but I couldn't get it to work. Worth trying again in the future.
# gr.load_chat(
#     "https://api.openai.com/v1",
#     token="sk-xxx",
#     # model="gpt-4o",
#     model="gpt-4o-audio-preview",
#     multimodal=True,
#     # type="messages",
#     # textbox=gr.MultimodalTextbox(),
#     textbox=gr.MultimodalTextbox(
#         interactive=True,
#         file_count="multiple",
#         placeholder="Enter message or upload file...",
#         show_label=False,
#         sources=["microphone", "upload"],
#     ),
# )


def create_audio_chat_tab(config: Config, api_key_input: gr.Textbox) -> None:
    async def create_reply(
        message: GradioMessage,
        _history: list[gr.ChatMessage],
        model: str,
        stream: bool,
        state: VoiceChatState,
        api_key: str,
        request: gr.Request,
    ) -> AsyncGenerator[list[gr.ChatMessage] | gr.ChatMessage]:
        # Validate model is provided
        if not model or model == "no-models-available":
            error_msg = (
                "No chat model selected. Please switch to a different tab and return to this tab "
                "to populate the model list, or configure your OpenAI-compatible API endpoint."
            )
            raise gr.Error(error_msg)

        # Use the Speaches API proxy which handles audio generation
        openai_client = openai_client_from_gradio_req(request, config, api_key if api_key else None)

        state.openai_messages.append(gradio_message_to_openai_message(message))

        modalities: list[Modality] = ["text", "audio"]
        voice = "alloy"
        audio_format = "wav"  # Speaches API uses WAV for non-streaming

        try:
            chat_completion = await openai_client.chat.completions.create(
                messages=state.openai_messages,
                model=model,
                modalities=modalities,
                audio=ChatCompletionAudioParam(voice=voice, format=audio_format),
                stream=stream,
                n=1,
            )

            # Handle response based on whether streaming was requested and if audio is in modalities
            if isinstance(chat_completion, ChatCompletion):
                if "audio" not in modalities:
                    yield handle_text_reply(chat_completion, state)
                else:
                    yield handle_text_audio_reply(chat_completion, state)
            elif isinstance(chat_completion, AsyncStream):
                if "audio" not in modalities:
                    async for chat_message in handle_text_stream_reply(chat_completion, state):
                        yield chat_message
                else:
                    # Audio streaming - try the stream reply handler
                    async for chat_messages in create_text_audio_stream_reply(chat_completion, state):
                        yield chat_messages
            else:
                raise ValueError(f"Unsupported response type: {type(chat_completion)}")
        except Exception as e:
            logger.exception("Error during chat completion")
            # If streaming failed and we were trying to stream with audio, retry without streaming
            if stream and "audio" in modalities:
                try:
                    logger.info("Streaming failed, retrying without streaming for audio modality")
                    chat_completion = await openai_client.chat.completions.create(
                        messages=state.openai_messages,
                        model=model,
                        modalities=modalities,
                        audio=ChatCompletionAudioParam(voice=voice, format="wav"),
                        stream=False,
                        n=1,
                    )
                    yield handle_text_audio_reply(chat_completion, state)
                except Exception as e2:
                    logger.exception("Error during fallback chat completion")
                    raise gr.Error(str(e2))
            else:
                raise gr.Error(str(e))

    async def update_chat_model_dropdown() -> gr.Dropdown:
        # NOTE: not using `openai_client_from_gradio_req` because we aren't intrested in making API calls to `speaches` but rather to whatever the user specified as LLM api
        openai_client = AsyncOpenAI(
            base_url=config.chat_completion_base_url,
            api_key=config.chat_completion_api_key.get_secret_value(),
            max_retries=0,
        )
        try:
            models = (await openai_client.models.list()).data
            model_ids: list[str] = [model.id for model in models]
        except Exception:
            logger.exception("Failed to fetch models from API")
            model_ids = []

        if not model_ids:
            return gr.Dropdown(
                choices=["no-models-available"],
                label="Chat Model",
                value="no-models-available",
                info="No models found. Check your API endpoint configuration.",
            )
        return gr.Dropdown(
            choices=model_ids,
            label="Chat Model",
            value=model_ids[0],
        )

    with gr.Tab(label="Audio Chat") as tab:
        state = gr.State(VoiceChatState())
        chat_model_dropdown = gr.Dropdown(
            choices=[],
            label="Chat Model",
            value="",
            info="Select a model from your OpenAI-compatible API endpoint.",
        )
        stream_checkbox = gr.Checkbox(label="Stream", value=True)
        gr.ChatInterface(
            type="messages",
            multimodal=True,  # I don't think this does anything according to https://www.gradio.app/guides/creating-a-chatbot-fast#multimodal-chat-interface
            fn=create_reply,
            textbox=gr.MultimodalTextbox(
                interactive=True,
                file_count="multiple",  # TODO: verify if this works
                placeholder="Enter message or upload file...",
                sources=["microphone", "upload"],
                # value="Count from 1 to 5",  # HACK: for easier testing
            ),
            additional_inputs=[chat_model_dropdown, stream_checkbox, state, api_key_input],
        )

        # FIXME: doesn't work when this is the first tab that gets loaded
        tab.select(
            update_chat_model_dropdown,
            inputs=None,
            outputs=[chat_model_dropdown],
        )
