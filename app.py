import gradio as gr
from transformers import pipeline

# This loads GPT-2 directly into your Space's CPU memory
# It will take a few moments to download the first time the Space boots up
generator = pipeline("text-generation", model="gpt2")

def respond(
    message,
    history: list[dict[str, str]],
    system_message,
    max_tokens,
    temperature,
    top_p,
):
    # Format the prompt so GPT-2 can understand the conversation flow
    prompt = f"{system_message}\n\n"
    for turn in history:
        if turn['role'] == 'user':
            prompt += f"User: {turn['content']}\n"
        else:
            prompt += f"Bot: {turn['content']}\n"
    
    prompt += f"User: {message}\nBot:"

    # Generate text locally
    # Note: Base GPT-2 does not natively support true real-time streaming,
    # so we generate the full text block and yield it at the end.
    result = generator(
        prompt, 
        max_new_tokens=max_tokens, 
        temperature=float(temperature),
        top_p=float(top_p),
        do_sample=True,
        pad_token_id=50256 # Default GPT-2 EOS token ID to suppress warnings
    )
    
    # Extract only the newly generated text coming after our prompt
    full_text = result[0]['generated_text']
    new_text = full_text[len(prompt):].strip()
    
    yield new_text

chatbot = gr.ChatInterface(
    respond,
    additional_inputs=[
        gr.Textbox(value="You are a helpful AI assistant that completes text.", label="System message"),
        gr.Slider(minimum=1, maximum=150, value=50, step=1, label="Max new tokens"),
        gr.Slider(minimum=0.1, maximum=2.0, value=0.7, step=0.1, label="Temperature"),
        gr.Slider(minimum=0.1, maximum=1.0, value=0.9, step=0.05, label="Top-p (nucleus sampling)"),
    ],
)

with gr.Blocks() as demo:
    chatbot.render()

if __name__ == "__main__":
    demo.launch()