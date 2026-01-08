
import gradio as gr

def greet(name):
    return f"Hello, {name}! Welcome to Gradio on Colab."

iface = gr.Interface(fn=greet, inputs="text", outputs="text")

iface.launch(share=True, debug=True)
