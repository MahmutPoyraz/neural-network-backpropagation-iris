# iris-classifier-from-scratch

A feedforward neural network trained on the UCI Iris dataset using backpropagation — implemented from scratch in pure Python. No scikit-learn, no TensorFlow, no external ML libraries.

## Architecture

**4 → 12 → 3**

- Input: 4 features (sepal/petal length & width)
- Hidden: 12 neurons, sigmoid activation
- Output: 3 classes (Setosa, Versicolor, Virginica)

Hidden neuron count and initial weight scale are derived from student ID `230206007`:
- Digit sum = 20 → hidden neurons = 8 + (20 mod 8) = **12**
- Last two digits = 07 → weight scale = **0.07**

## Usage

```bash
# Install dependencies
pip install matplotlib numpy

# Train the network
python main.py

# Generate visualizations
python visualize.py
```


## Dataset

UCI Iris Dataset — R.A. Fisher (1936)  
License: CC BY 4.0  
Source: https://archive.ics.uci.edu/dataset/53/iris  

Downloaded automatically when running `main.py`.


## Files

```
├── main.py            # Neural network + training
├── visualize.py       # Generates 6 training figures
├── ProjectReport.pdf  # Full project report
└── README.md
```