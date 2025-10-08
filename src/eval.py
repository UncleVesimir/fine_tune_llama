import matplotlib.pyplot as plt
from transformers.trainer_utils import TrainOutput


class PlottingCallback(TrainerCallback):
    """
    A custom callback that plots training and evaluation metrics after each evaluation.
    """
    def on_evaluate(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        """
        Event called after an evaluation.
        """
        # The state.log_history contains all logs. We need to wrap it for the plotting function.
        # The plotting function expects an object with a `log_history` attribute.
        history_for_plotting = SimpleNamespace(log_history=state.log_history)
        if state.is_world_process_zero:
            self.plot_training_history(history_for_plotting, args.output_dir)

    def plot_training_history(history: TrainOutput, output_dir: str):
        """
        Plots training/evaluation loss and evaluation perplexity from the training history.

        Args:
            history (TrainOutput): The training history object from the Trainer.
            output_dir (str): The directory where the plot will be saved.
        """
        # Separate training and evaluation logs
        train_logs = [log for log in history.log_history if 'loss' in log and 'eval_loss' not in log and 'epoch' in log]
        eval_logs = [log for log in history.log_history if 'eval_loss' in log and 'epoch' in log]

        if not train_logs and not eval_logs:
            print("No history found to plot.")
            return

        # Create a figure with two subplots, sharing the x-axis
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 12), sharex=True)

        # --- Plot 1: Training and Evaluation Loss ---
        ax1.plot([log['step'] for log in train_logs], [log['loss'] for log in train_logs], label='Training Loss')
        ax1.plot([log['step'] for log in eval_logs], [log['eval_loss'] for log in eval_logs], label='Evaluation Loss', marker='o')
        ax1.set_title('Training & Evaluation Loss')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True)

        # --- Plot 2: Evaluation Perplexity ---
        # Check if perplexity was calculated
        if 'eval_perplexity' in eval_logs[0]:
            ax2.plot([log['step'] for log in eval_logs], [log['eval_perplexity'] for log in eval_logs], label='Evaluation Perplexity', color='green', marker='o')
            ax2.set_title('Evaluation Perplexity')
            ax2.set_ylabel('Perplexity')
            ax2.legend()
            ax2.grid(True)

        plt.xlabel('Steps')
        plt.tight_layout()
        plt.savefig(f"{output_dir}/training_metrics.png")
        print(f"Training metrics plot saved to {output_dir}/training_metrics.png")

def compute_metrics(eval_pred):
"""
Computes perplexity from the evaluation predictions.
"""
# The Trainer passes logits and labels, but we only need the loss,
# which is calculated by default and included in the metrics.
# We can extract it from the model's output during evaluation.
# Here, we'll just return the loss and calculate perplexity from it.
loss = eval_pred.metrics["eval_loss"]
perplexity = math.exp(loss)
return {"perplexity": perplexity, "loss": loss}