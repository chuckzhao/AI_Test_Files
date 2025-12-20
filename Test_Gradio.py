import gradio as gr

def echo_fn(message, history):
    # history is managed by ChatInterface, you just return a string
    return f"You said: {message}"

demo = gr.ChatInterface(
    fn=echo_fn,
    title="Echo Chat (sanity check)",
)

if __name__ == "__main__":
    demo.launch()
