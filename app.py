import gradio as gr
from transformers import pipeline

# Loading a highly optimized, compact base language model for text completion
generator = pipeline("text-generation", model="Qwen/Qwen2.5-0.5B")

def complete_sentence(text, max_tokens, temperature, top_p):
    if not text.strip():
        return "Please enter an incomplete sentence..."
        
    # Generate the completion
    result = generator(
        text, 
        max_new_tokens=max_tokens, 
        temperature=float(temperature),
        top_p=float(top_p),
        do_sample=True,
        pad_token_id=generator.tokenizer.eos_token_id
    )
    
    full_text = result[0]['generated_text']
    
    # Clean up the output to keep it on the same line/sentence block
    # This prevents the model from starting a new paragraph or script
    lines = full_text.split('\n')
    clean_completion = lines[0] if lines else full_text
    
    return clean_completion

# Customizing the UI to be a text completer instead of a chatbot
with gr.Blocks() as demo:
    gr.Markdown("# 📝 Text Autocomplete Engine")
    gr.Markdown("Type an incomplete phrase below, and the model will predict the rest of the sentence.")
    
    with gr.Row():
        with gr.Column():
            input_text = gr.Textbox(
                label="Your Incomplete Sentence", 
                placeholder="Once upon a time, in a galaxy far..."
            )
            
            # Generation settings
            max_tokens = gr.Slider(minimum=1, maximum=100, value=25, step=1, label="Max completion tokens")
            temperature = gr.Slider(minimum=0.1, maximum=1.5, value=0.6, step=0.1, label="Creativity (Temperature)")
            top_p = gr.Slider(minimum=0.1, maximum=1.0, value=0.9, step=0.05, label="Top-p")
            
            submit_btn = gr.Button("Predict Complete Sentence", variant="primary")
            
        with gr.Column():
            output_text = gr.Textbox(label="Predicted Output", interactive=False)
            
    # Trigger prediction on button click or pressing enter
    submit_btn.click(
        fn=complete_sentence, 
        inputs=[input_text, max_tokens, temperature, top_p], 
        outputs=output_text
    )
    input_text.submit(
        fn=complete_sentence, 
        inputs=[input_text, max_tokens, temperature, top_p], 
        outputs=output_text
    )

if __name__ == "__main__":
    demo.launch()
    