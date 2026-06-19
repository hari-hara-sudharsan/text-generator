import gradio as gr
from transformers import pipeline

# We switch from raw gpt2 to a lightweight instruct model that understands chat format
generator = pipeline("text-generation", model="Qwen/Qwen2.5-0.5B-Instruct")

def respond(
    message,
    history: list[dict[str, str]],
    system_message,
    max_tokens,
    temperature,
    top_p,
):
    # Formulate messages in the proper OpenAI-style format that the chat model expects
    messages = [{"role": "system", "content": system_message}]
    
    for turn in history:
        messages.append({"role": turn['role'], "content": turn['content']})
        
    messages.append({"role": "user", "content": message})

    # Use the model's built-in chat template to format the string perfectly
    prompt = generator.tokenizer.apply_chat_template(
        messages, 
        tokenize=False, 
        add_generation_prompt=True
    )

    # Generate text locally
    result = generator(
        prompt, 
        max_new_tokens=max_tokens, 
        temperature=float(temperature),
        top_p=float(top_p),
        do_sample=True,
        pad_token_id=generator.tokenizer.eos_token_id
    )
    
    # Extract only the assistant's reply
    full_text = result[0]['generated_text']
    new_text = full_text[len(prompt):].strip()
    
    yield new_text

chatbot = gr.ChatInterface(
    respond,
    additional_inputs=[
        gr.Textbox(value="You are a helpful AI assistant.", label="System message"),
        gr.Slider(minimum=1, maximum=512, value=150, step=1, label="Max new tokens"),
        gr.Slider(minimum=0.1, maximum=2.0, value=0.7, step=0.1, label="Temperature"),
        gr.Slider(minimum=0.1, maximum=1.0, value=0.9, step=0.05, label="Top-p (nucleus sampling)"),
    ],
)

with gr.Blocks() as demo:
    chatbot.render()

if __name__ == "__main__":
    demo.launch()