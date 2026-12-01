# Physics-Informed Neural Network for the Damped Harmonic Oscillator

Undergraduate thesis (TCC), Physics, Universidade Federal de São Carlos (UFSCar), 2025.

[!\[Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/PPavoleti/tcc-pinn-harmonic-oscillator/blob/main/PINN_osc_harmonico_PVI.ipynb)

[!\[Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/161RYzRHbnJHuSMIF4zm6S2pbOtedW3pl?usp=sharing)



## Overview

A physics-informed neural network (PINN) written in PyTorch that solves the initial value problem of the underdamped harmonic oscillator:

```
y'' + 2δ·y' + ω₀²·y = 0,    y(0) = 1,   y'(0) = 0,   x ∈ \[0, 1]
```

with δ = 2 and ω₀ = 20. The network is trained with the ODE residual and the initial conditions, and its prediction is compared with the analytical solution.

<!-- TODO: insert the final comparison figure (exact solution vs. network prediction) as docs/result.png and the training GIF as docs/pinn.gif, then reference them here:
!\[PINN result](docs/result.png)

## Method

|Item|Choice|
|-|-|
|Network|Fully connected, 1 → 50 → 50 → 1, `tanh` activations|
|Optimizer|Adam, learning rate 1e-3|
|Epochs|20,000|
|Collocation points|30 points in \[0, 1] for the physics loss|
|Loss|ODE residual (weighted by 1e-4) + initial-condition terms for y(0) and y'(0)|
|Reference|Analytical solution of the underdamped oscillator|

Derivatives of the network output are obtained with PyTorch automatic differentiation (`torch.autograd.grad`).

## How to run

```bash
pip install -r requirements.txt
jupyter notebook PINN\_osc\_harmonico\_PVI.ipynb
```

Or use the Colab badge above.

## Repository structure

```
.
├── PINN\_osc\_harmonico\_PVI.ipynb   # model, training loop and plots
├── requirements.txt
├── docs/                          # figures and training GIF
├── CITATION.cff
└── LICENSE                        # MIT
```

## Author

Paulo César Souza Pavoleti

* ORCID: [0000-0003-3034-3410](https://orcid.org/0000-0003-3034-3410)
* Lattes link: ttps://lattes.cnpq.br/7386653839257167
* LinkedIn link: **https://www.linkedin.com/in/paulopavoleti/**



\---

## Português

Código desenvolvido para o Trabalho de Conclusão de Curso em Física na UFSCar (2025). Uma rede neural informada pela física (PINN), em PyTorch, resolve o problema de valor inicial do oscilador harmônico subamortecido e é comparada com a solução analítica. Para executar, instale as dependências com `pip install -r requirements.txt` e abra o notebook, ou use o botão do Colab.

