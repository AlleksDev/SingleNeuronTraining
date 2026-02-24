import numpy as np
import os

from neuron import Neuron
from visualization import plot_error_evolution, plot_weight_evolution, generate_report


def load_dataset(filepath):
    data = np.loadtxt(filepath, delimiter=',')
    return np.matrix(data)


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_path = os.path.join(script_dir, "dataset.csv")
    results_dir = os.path.join(script_dir, "results")
    
    data = load_dataset(dataset_path)
    
    print("ARTIFICIAL NEURON - PERCEPTRON TRAINING")
    print("=" * 60)
    print(f"\nDataset: {dataset_path}")
    print(f"Shape: {data.shape} (samples x columns)")
    print(data)
    print()
    
    N_ITER = 150
    LAMBDA_VALUES = [1, 55, 0.1, 0.01, 1e-6]
    RANDOM_STATE = None  # None para variar entre ejecuciones, o un número fijo para reproducibilidad
    
    error_results = {}       # {lambda: error_history}
    trained_neurons = {}     # {lambda: Neuron}
    
    for lr in LAMBDA_VALUES:
        neuron = Neuron(random_state=RANDOM_STATE)
        neuron.load_data(data)
        neuron.initialize_weights()
        neuron.train_perceptron(lr=lr, n_iter=N_ITER)
        
        error_results[lr] = neuron.get_error_history()
        trained_neurons[lr] = neuron
        
        print(f"Lambda = {lr:<10} | Final errors: {neuron.get_error_history()[-1]} | Error norm: {neuron.get_error_norm():.4f}")
    
    print()
    
    print("GENERATING PLOTS...")
    
    error_plot_path = os.path.join(results_dir, "error_evolution.png")
    plot_error_evolution(error_results, save=True, output_path=error_plot_path, show=False)
    
    best_neuron = trained_neurons[LAMBDA_VALUES[0]]
    weight_plot_path = os.path.join(results_dir, "weight_evolution.png")
    plot_weight_evolution(best_neuron, lr_label=str(LAMBDA_VALUES[0]), save=True, output_path=weight_plot_path, show=False)
    
    print("TRAINING REPORT")
    
    report_path = os.path.join(results_dir, "training_report.txt")
    generate_report(trained_neurons, output_path=report_path)
    
    print("LITO")


if __name__ == "__main__":
    main()
