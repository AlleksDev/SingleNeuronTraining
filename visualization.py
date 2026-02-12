"""
Visualization functions for Neuron training.
Generates plots for error and weight evolution.
"""

import numpy as np
import matplotlib.pyplot as plt
import os


def plot_error_evolution(results, save=False, output_path=None, show=True):
    """
    Generate a plot of error evolution across epochs for multiple lambda values.
    
    Parameters:
    -----------
    results : dict
        Dictionary {lambda_value: error_history_list}.
    save : bool
        If True, save the plot to a file.
    output_path : str
        Path where to save the plot.
    show : bool
        If True, display the plot interactively.
    """
    colors = plt.cm.tab10(np.linspace(0, 1, len(results)))
    
    plt.figure(figsize=(12, 7))
    
    for (lr_val, errors), color in zip(results.items(), colors):
        epochs = range(1, len(errors) + 1)
        plt.plot(epochs, errors, linewidth=2, color=color, label=f'λ = {lr_val}')
    
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Number of Errors', fontsize=12)
    plt.title('Error Evolution Across Epochs', fontsize=14, fontweight='bold')
    plt.legend(loc='best', fontsize=10)
    plt.grid(True, linestyle='--', alpha=0.7)
    
    plt.tight_layout()
    
    if save and output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Error plot saved to: {output_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


def plot_weight_evolution(neuron, lr_label, save=False, output_path=None, show=True):
    history = neuron.get_weight_history()
    n_weights = history[0].shape[0]
    epochs = range(len(history))
    
    # Extract values of each weight across epochs
    weight_values = {f'w{i}': [] for i in range(n_weights)}
    for epoch_weights in history:
        for i in range(n_weights):
            weight_values[f'w{i}'].append(float(epoch_weights[i, 0]))
    
    # Colors for each weight
    colors = plt.cm.viridis(np.linspace(0, 1, n_weights))
    
    plt.figure(figsize=(12, 7))
    
    for i, (name, values) in enumerate(weight_values.items()):
        label = 'bias (w0)' if i == 0 else f'weight {i} (w{i})'
        plt.plot(epochs, values, linewidth=2, color=colors[i], label=label)
    
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Weight Value', fontsize=12)
    plt.title(f'Weight Evolution Across Epochs (λ = {lr_label})', fontsize=14, fontweight='bold')
    plt.legend(loc='best', fontsize=10)
    plt.grid(True, linestyle='--', alpha=0.7)
    
    plt.tight_layout()
    
    if save and output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Weight plot saved to: {output_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


def generate_report(trained_neurons, output_path=None):
    lines = []
    
    for lr_val, neuron in trained_neurons.items():
        initial_weights = neuron.get_initial_weights()
        final_weights = neuron.get_weights()
        error_norm = neuron.get_error_norm()
        n_weights = initial_weights.shape[0]
        
        lines.append(f"Lambda = {lr_val}")
        lines.append(f"{'Weight':<15} {'Initial':<20} {'Final':<20}")
        lines.append("-" * 55)
        
        for i in range(n_weights):
            name = "bias (w0)" if i == 0 else f"w{i}"
            v_initial = float(initial_weights[i, 0])
            v_final = float(final_weights[i, 0])
            lines.append(f"{name:<15} {v_initial:<20.6f} {v_final:<20.6f}")
        
        lines.append(f"(Error): {error_norm:.6f}")
        lines.append("")
    
    content = "\n".join(lines)
    
    print(content)
    
    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(content)
        print(f"\nReport saved to: {output_path}")
    
    return content
