import gradio as gr
from huggingface_hub import InferenceClient

def respond(
    message,
    history: list[dict[str, str]],
    system_message,
    max_tokens,
    temperature,
    top_p,
):
    # We are pointing this directly to the standard pretrained 'gpt2' model
    client = InferenceClient(model="gpt2")

    # GPT-2 doesn't inherently understand standard system/user/assistant chat roles perfectly,
    # so we stitch the history together into a text prompt it can autocomplete.
    prompt = f"{system_message}\n\n"
    for turn in history:
        prompt += f"User: {turn['content']}\n" if turn['role'] == 'user' else f"Bot: {turn['content']}\n"
    
    prompt += f"User: {message}\nBot:"

    response = ""
    # GPT-2 uses text_generation instead of chat_completion because it's a base completion model
    for token in client.text_generation(
        prompt,
        max_new_tokens=max_tokens,
        stream=True,
        temperature=temperature,
        top_p=top_p,
    ):
        response += token
        yield response

"""
For information on how to customize the ChatInterface, peruse the gradio docs: https://www.gradio.app/docs/chatinterface
"""
chatbot = gr.ChatInterface(
    respond,
    additional_inputs=[
        gr.Textbox(value="You are a helpful AI assistant that completes text.", label="System message"),
        gr.Slider(minimum=1, maximum=256, value=50, step=1, label="Max new tokens"), # GPT2 works best with shorter outputs
        gr.Slider(minimum=0.1, maximum=2.0, value=0.7, step=0.1, label="Temperature"),
        gr.Slider(
            minimum=0.1,
            maximum=1.0,
            value=0.9,
            step=0.05,
            label="Top-p (nucleus sampling)",
        ),
    ],
)

with gr.Blocks() as demo:
    chatbot.render()

if __name__ == "__main__":
    demo.launch()