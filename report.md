# Report — Hybrid AI for PDE Modeling (2D Poisson Problem)

---

## 1. Methods Tested

Three models were implemented and compared, following a progression from generic to physics-aware.

### MLP Baseline (non-informed)
A fully connected network with 3 hidden layers of 512 neurons.
The input grid is flattened to a vector, passed through the network, and reshaped back to the grid.
This model has no knowledge of the spatial structure of the problem.
- 15,285,824 parameters

### CNN Baseline (spatially structured)
An encoder-decoder convolutional network with residual blocks (3 encoder stages of 32, 64, 128 channels).
Max-pooling is used for downsampling; bilinear interpolation restores exact spatial dimensions in the decoder.
The CNN exploits the locality and translational equivariance of the Laplacian operator, but adds no explicit physics.
- 742,689 parameters

### PINN-CNN v1 (physics-informed, hybrid loss)
Same CNN architecture as above, trained with a hybrid loss:

    Loss = MSE(u_pred, u_true) + lambda * || -Delta_h(u_pred) - f ||^2

where the Laplacian is computed in physical units via a fixed 5-point finite-difference convolution kernel.
Lambda = 0.1. This penalises predictions that do not satisfy the Poisson equation.

### PINN-CNN v2 (improved physics loss, normalised)
Same architecture, but the PDE residual is computed in normalised grid-index units (no division by dx^2),
which avoids the numerical amplification (~x1936) that destabilises v1:

    Loss = MSE(u_pred, u_true) + 0.05 * MSE(Lap_grid(u_pred), Lap_grid(u_true))

The two loss terms are of comparable magnitude (ratio ~20x, well below the critical threshold).

---

## 2. Training Setup

| Parameter | Value |
|---|---|
| Dataset | 800 training samples, 100 private test samples |
| Grid | 120 x 120, uniform, domain [0,1]^2 |
| Train / Val split | 85% / 15% (680 train, 120 val), fixed seed |
| Normalisation | Zero-mean, unit-variance on training statistics (separately for f and u) |
| Batch size | 16 |
| Epochs | 80 |
| Optimiser | Adam |
| Learning rate | 5e-4 (MLP), 1e-3 (CNN, PINN) |
| LR scheduler | ReduceLROnPlateau (patience=8, factor=0.5) |
| Best model | Saved at lowest validation MSE across all epochs |
| Hardware | GPU (CUDA) |

---

## 3. Evaluation Protocol

Models are evaluated in physical (denormalised) units on two sets:
- **Validation set** (120 samples, same (a,b) distribution as training)
- **Private test set** (100 samples, different (a,b) distribution from training)

Metrics reported:
- **MSE** — Mean Squared Error
- **RMSE** — Root Mean Squared Error (main ranking criterion)
- **MAE** — Mean Absolute Error
- **PDE residual L2** — measures how well the predicted field satisfies -Delta u = f

Visual comparisons (ground truth / prediction / absolute error maps) are provided in the notebook for 3 test samples per model.

---

## 4. Results

### Quantitative metrics

| Model    | Val RMSE  | Test RMSE | Val MAE   | Test MAE  | PDE residual (test) |
|----------|-----------|-----------|-----------|-----------|---------------------|
| MLP      | 1.09e-04  | 3.26e-03  | 8.31e-05  | 2.59e-03  | 7947                |
| CNN      | 3.24e-04  | 2.56e-03  | 2.25e-04  | 2.15e-03  | 1.58                |
| PINN v1  | 6.14e-04  | 2.35e-03  | 4.40e-04  | 2.02e-03  | 0.28                |

### Key observations

- The MLP achieves the best validation score but the worst test score.
  The gap (1.09e-4 vs 3.26e-3) is a clear sign of severe overfitting: 15M parameters
  trained on 680 samples memorise the training distribution rather than learning the operator.

- The CNN generalises better (test RMSE = 2.56e-3) despite a weaker validation score.
  The spatial inductive bias (locality, equivariance) is well suited to the Laplacian structure.

- The PINN v1 achieves the best test RMSE (2.35e-3) despite the worst validation score.
  The physics penalty acts as a regulariser that prevents overfitting to the training distribution
  of (a,b) parameters, improving out-of-distribution generalisation on the private test set.
  Its PDE residual (0.28) is 5x lower than the CNN (1.58) and 28,000x lower than the MLP (7947).

---

## 5. Interpretation

### Why the MLP fails to generalise
The MLP has no structural prior: each output pixel is connected to every input pixel through dense layers.
With a 120x120 grid, the first layer alone has 14,400 x 512 = 7.4M weights.
The model overfits the training parameter distribution and cannot generalise to unseen (a,b) values.

### Why the CNN generalises better
Convolutions are local and equivariant — they match the structure of the Poisson operator,
which depends only on local neighbourhoods.
This reduces the effective model capacity without sacrificing expressiveness.

### Why the PINN generalises best (on test)
The Poisson equation is universal: it holds for *any* (a,b) parameters.
By penalising PDE residuals during training, the model is pushed towards solutions
that are physically consistent regardless of the specific forcing function.
This makes it more robust to the distribution shift between training and test parameters.

The validation score is lower because physics regularisation introduces a constraint
that slightly limits fitting of the training data — this is the classical bias-variance trade-off.
On the private test set (out-of-distribution), the physics prior compensates for the lack of data coverage.

### PINN v1 vs v2
The v1 loss computes the Laplacian in physical units, which involves dividing by dx^2 = (1/119)^2,
amplifying the residual term by ~14,000. This creates an imbalance between the data and physics terms.
The v2 loss works in normalised grid-index units, keeping both terms comparable (ratio ~20x).
This should improve training stability and potentially close the gap between validation and test performance.

---

## 6. Conclusion

This experiment confirms that adding physical structure to a machine learning model
improves out-of-distribution generalisation, at the cost of slightly reduced in-distribution accuracy.
The best model on the private test set is the PINN-CNN, which combines the spatial inductive bias
of convolutions with an explicit PDE consistency penalty.

The progression MLP → CNN → PINN illustrates the three levels of inductive bias:
- **MLP**: no structural knowledge (universal approximator, poor generalisation)
- **CNN**: spatial/locality bias (matches the PDE structure implicitly)
- **PINN**: explicit physics knowledge (best out-of-distribution generalisation)
