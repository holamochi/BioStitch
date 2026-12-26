from .qwen import QWEN_ASSISTANT_END, QWEN_ASSISTANT_START, QWEN_CHAT_TEMPLATE


def get_chat_template(model_name):
    return QWEN_CHAT_TEMPLATE


def get_assistant_markers(model_name):
    return QWEN_ASSISTANT_START, QWEN_ASSISTANT_END
