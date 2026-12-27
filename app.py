"""Gradio interface for the AI study assistant."""
import gradio as gr

from assistant import SAMPLES, TASKS, StudyAssistant, build_messages

assistant = StudyAssistant()


def run(task, text):
    try:
        build_messages(task, text)  # validate first
        return assistant.generate(task, text) or "The model returned no answer. Try again."
    except ValueError as error:
        raise gr.Error(str(error))
    except RuntimeError:
        raise gr.Error("The model failed to run. Try shorter text.")


with gr.Blocks(title="AI Study Assistant") as demo:
    gr.Markdown("# AI Study Assistant\nAI answers can be wrong, so check them.")
    task = gr.Radio(list(TASKS), value="Summary", label="Task")
    sample = gr.Dropdown(list(SAMPLES), value=None, label="Sample text (optional)")
    text = gr.Textbox(lines=8, label="Your text")
    button = gr.Button("Generate", variant="primary")
    output = gr.Textbox(lines=10, label="Result")
    sample.change(lambda name: SAMPLES.get(name, ""), sample, text)
    button.click(run, [task, text], output)

if __name__ == "__main__":
    demo.launch(share=True)  # share link lets you open the app from Colab
