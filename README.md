Learn PDF with Roll‑Number‑Parameterized Non‑Linear Model
This assignment learns parameters of a custom probability density function for transformed NO₂ data from the India Air Quality dataset.

Problem
Given NO₂ values 
x
x, define a roll‑number–dependent transform:
z=T_r(x)=x+a_r sin(b_rx)
where
a_r=0.05(r mod 7)
b_r=0.3(r mod 5 + 1)
and r is the roll number of the student 
We then fit
p(z)=c exp(−λ(z−μ)^2)

by estimating λ,μ,c

Estimation Technique
Estimation method: Nonlinear least squares over histogram bin centers and densities, implemented via SciPy’s curve_fit.

How to Run
```
bash
pip install numpy pandas scipy matplotlib kagglehub
python main.py
```
This will print the learned parameters and display a plot of the empirical density of z and the fitted p(z).
