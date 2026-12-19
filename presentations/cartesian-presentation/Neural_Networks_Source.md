---
title: Neural Networks by Hand
subtitle: From a single neuron to a complete training step
lang: en
---

<div class="intro">

**Independent Study · Lesson 1**

This lesson develops a neural network from first principles. We will build a small network, understand the functions it can represent, and perform a complete training step using only linear algebra and calculus. The goal is to understand what machine learning libraries automate, rather than treating their operations as a black box.

The numerical example follows the independent-study notes. The explanations of feature spaces, matrix notation, Taylor approximations and dataset-level training extend the original hand calculation.

</div>

## Learning objectives

By the end, you should be able to:

- Explain weights, biases, pre-activations and nonlinear activations.
- Construct a two-neuron hidden layer and represent it using matrices and vectors.
- Perform a forward pass and explain why this architecture can represent XOR.
- Construct a loss function and interpret its derivatives as local sensitivities.
- Apply the chain rule to calculate all nine parameter gradients.
- Perform gradient descent and verify the result with a second forward pass.
- Distinguish a network's representational capacity from its ability to learn.

# Part I — Constructing a neural network

## 1. The individual neuron

A neuron receives numerical inputs, multiplies each by its corresponding weight, adds the weighted inputs together, and adds a bias. The result is called the **pre-activation value**. An activation function then transforms that value into the neuron's output.

For two inputs, the equations are

$$z=w_1x_1+w_2x_2+b,\qquad h=\phi(z).$$

Equivalently, the entire neuron is the function

$$\boxed{h=\phi(w_1x_1+w_2x_2+b).}$$

<!--FIG:neuron-->

| Symbol | Meaning |
|---|---|
| $x_i$ | Input data received by the neuron |
| $w_i$ | Weight controlling the magnitude and sign of the input's contribution |
| $b$ | Bias shifting the weighted sum |
| $z$ | Pre-activation value, before the activation function |
| $\phi$ | Activation function |
| $h$ | Activation, or output of the neuron |

The **weights and biases are trainable parameters**: the network adjusts them during training to improve its predictions. The input values in this example are supplied data, not parameters to be optimized. (Some architectures also learn embeddings or other representations of inputs, but the distinction here is between the supplied data and the network's parameters.)

### 1.1 A numerical example

Choose the weights and bias

$$w_1=1,\qquad w_2=-1,\qquad b=0,$$

and the inputs

$$x_1=2,\qquad x_2=1.$$

The pre-activation is

$$\begin{aligned}z&=w_1x_1+w_2x_2+b\\&=(1)(2)+(-1)(1)+0\\&=2-1=1.\end{aligned}$$

Why does this particular neuron calculate the difference between its inputs? A weight of exactly $1$ preserves an input, while a weight of exactly $-1$ reverses its sign. Substituting the weights symbolically gives

$$z=(1)x_1+(-1)x_2+0=x_1-x_2.$$

The expression applies to any real-valued inputs, not only 2 and 1. Choosing different weights changes the function the neuron represents. A weight of 2, for instance, doubles a contribution; a weight of 0 removes it. A general positive weight need not preserve magnitude, but it does preserve sign.

## 2. Activation functions

### 2.1 Why nonlinearity matters

Suppose we stack two layers without nonlinear activations:

$$\mathbf h=W_1\mathbf x+\mathbf b_1,\qquad \hat{\mathbf y}=W_2\mathbf h+\mathbf b_2.$$

Substitute the first expression into the second:

$$\begin{aligned}\hat{\mathbf y}&=W_2(W_1\mathbf x+\mathbf b_1)+\mathbf b_2\\&=(W_2W_1)\mathbf x+W_2\mathbf b_1+\mathbf b_2\\&=A\mathbf x+\mathbf d.\end{aligned}$$

The result is another **affine** transformation (a linear transformation plus a constant). Regardless of how many affine layers we stack, their composition is still affine. Depth alone does not introduce the ability to represent nonlinear relationships.

Nonlinear hidden activations break this restriction. Not every activation needs to be nonlinear: our output layer will use the identity function. The essential point is that the network must contain nonlinearity somewhere to represent nonlinear functions.

### 2.2 Common activation functions

<!--FIG:activations-->

| Activation | Formula | Range |
|---|---|---|
| ReLU | $\max(0,z)$ | $[0,\infty)$ |
| Sigmoid | $1/(1+e^{-z})$ | $(0,1)$ |
| Tanh | $\tanh(z)$ | $(-1,1)$ |
| Identity | $z$ | $\mathbb R$ |

For this lesson we choose the **Rectified Linear Unit (ReLU)** because it is simple to evaluate and differentiate away from zero:

$$\boxed{\operatorname{ReLU}(z)=\max(0,z)=\begin{cases}0,&z\leq0,\\z,&z>0.\end{cases}}$$

ReLU sets nonpositive values to zero and preserves positive values. Although its two pieces are linear, ReLU as a whole is nonlinear because its slope changes at zero. Standard ReLU does not scale negative values by a small factor; that is a variant called Leaky ReLU.

### 2.3 Apply ReLU to our neuron

With our parameters, the complete function is

$$h=\max(0,x_1-x_2).$$

For our selected inputs, $z=1$ and $h=\max(0,1)=1$.

| $x_1$ | $x_2$ | $z=x_1-x_2$ | $h=\operatorname{ReLU}(z)$ |
|---:|---:|---:|---:|
| 2 | 1 | 1 | 1 |
| 1 | 2 | −1 | 0 |
| 2 | 2 | 0 | 0 |
| 5 | 2 | 3 | 3 |
| 1 | 5 | −4 | 0 |

<!--FIG:relu-->

The neuron detects **how much the first input exceeds the second**. If the first input does not exceed the second, the output is zero. The pre-activation calculates the signed difference; the activation preserves only its positive part.

### 2.4 What does the bias do?

Allow the bias to vary while retaining the two weights:

$$h=\max(0,x_1-x_2+b).$$

A positive activation requires $x_1-x_2+b>0$, or

$$x_1-x_2>-b.$$

| Bias | Condition for a positive output |
|---:|---|
| 0 | $x_1-x_2>0$ |
| −1 | $x_1-x_2>1$ |
| −2 | $x_1-x_2>2$ |
| 1 | $x_1-x_2>-1$ |

A bias shifts the threshold at which the neuron activates. It lets a neuron respond even when a particular weighted sum would otherwise be too small, or suppress its response until the sum is large enough.

<!--WIDGET:neuron-->

## 3. Constructing a hidden layer with two neurons

Introduce a second neuron that receives the same two inputs but uses the opposite weights. Both biases are initially zero.

$$\begin{aligned}z_1&=w_{11}x_1+w_{12}x_2+b_1=x_1-x_2,\\z_2&=w_{21}x_1+w_{22}x_2+b_2=-x_1+x_2.\end{aligned}$$

Applying ReLU gives

$$h_1=\max(0,x_1-x_2),\qquad h_2=\max(0,x_2-x_1).$$

| Parameter | Neuron 1 | Neuron 2 |
|---|---:|---:|
| Weight for $x_1$ | 1 | −1 |
| Weight for $x_2$ | −1 | 1 |
| Bias | 0 | 0 |

<!--FIG:hidden-->

| Inputs $(x_1,x_2)$ | $z_1$ | $z_2$ | $h_1$ | $h_2$ |
|---|---:|---:|---:|---:|
| (2,1) | 1 | −1 | 1 | 0 |
| (1,2) | −1 | 1 | 0 | 1 |
| (2,2) | 0 | 0 | 0 | 0 |
| (5,2) | 3 | −3 | 3 | 0 |
| (2,5) | −3 | 3 | 0 | 3 |

### 3.1 Feature extraction

The first neuron detects how much $x_1$ exceeds $x_2$; the second detects how much $x_2$ exceeds $x_1$. We have changed our representation of the data from the two original values to their two directional differences:

$$(x_1,x_2)\longmapsto(h_1,h_2).$$

This is a small example of **feature extraction**. Rather than passing the original inputs straight to the prediction, the hidden layer constructs new quantities that may be more useful for the task. Here we designed those features manually. In a trained neural network, useful internal representations generally emerge through optimization of the parameters, rather than being explicitly specified by a programmer.

## 4. Adding an output neuron

Combine the hidden activations using two new weights and a bias:

$$\boxed{\hat y=v_1h_1+v_2h_2+c.}$$

The symbol $\hat y$ denotes the prediction, while $y$ will denote the desired or observed target. Initially choose

$$v_1=v_2=\tfrac12,\qquad c=0.$$

The output bias is initially zero, not absent: it is a trainable parameter. The output activation is the identity, so the weighted sum is already the final prediction.

<!--FIG:network-->

### 4.1 A complete forward pass

Keep the inputs $x_1=2$, $x_2=1$.

1. Calculate the hidden pre-activations: $z_1=2-1=1$ and $z_2=-2+1=-1$.
2. Apply ReLU: $h_1=1$ and $h_2=0$.
3. Compute the output: $\hat y=\tfrac12(1)+\tfrac12(0)+0=\tfrac12$.

A **forward pass** propagates information through a network from inputs to a prediction. It does not change the parameters. We will use the same operation both during training and when making predictions with a trained network.

### 4.2 What function have we constructed?

For any real number $a$, exactly one of $a$ and $-a$ is positive unless both are zero. Consequently,

$$\max(0,a)+\max(0,-a)=|a|.$$

Using $a=x_1-x_2$, we obtain

$$h_1+h_2=|x_1-x_2|.$$

With our initial output weights, the whole network therefore computes

$$\boxed{\hat y=\tfrac12|x_1-x_2|.}$$

<!--FIG:absolute-->

The network is a piecewise-linear, nonlinear function. Its simple components combine into a function that no single affine transformation could express over all real inputs.

## 5. Representing the network using matrices

Real networks may contain millions or billions of parameters. Writing one equation per neuron would quickly become unwieldy. Matrix notation allows us to express the same operations compactly and compute many neuron activations together.

Use the convention $w_{ij}$ = weight from input $j$ to hidden neuron $i$. Rows of the matrix correspond to receiving neurons, columns to inputs.

$$\mathbf x=\begin{pmatrix}x_1\\x_2\end{pmatrix},\qquad W=\begin{pmatrix}w_{11}&w_{12}\\w_{21}&w_{22}\end{pmatrix},\qquad \mathbf b=\begin{pmatrix}b_1\\b_2\end{pmatrix}.$$

The pre-activations and activations are now vectors:

$$\boxed{\mathbf z=W\mathbf x+\mathbf b,\qquad \mathbf h=\operatorname{ReLU}(\mathbf z).}$$

ReLU is applied **elementwise**: each coordinate of $\mathbf z$ is transformed separately. For the output weights, define a column vector $\mathbf v=(v_1,v_2)^T$. Transposing it gives a row vector so that the dot product with $\mathbf h$ is a scalar:

$$\hat y=\mathbf v^T\mathbf h+c.$$

### 5.1 Substitute the actual numbers

The input vector comes from our original choice $x_1=2$, $x_2=1$. It is not another parameter vector, and its order matters: the first entry is $x_1$.

$$\begin{aligned}\mathbf x&=\begin{pmatrix}2\\1\end{pmatrix},& W&=\begin{pmatrix}1&-1\\-1&1\end{pmatrix},\\\mathbf b&=\begin{pmatrix}0\\0\end{pmatrix},&\mathbf v&=\begin{pmatrix}1/2\\1/2\end{pmatrix},\quad c=0.\end{aligned}$$

Each row of $W$ multiplies the same input vector:

$$\mathbf z=\begin{pmatrix}1&-1\\-1&1\end{pmatrix}\begin{pmatrix}2\\1\end{pmatrix}+\begin{pmatrix}0\\0\end{pmatrix}=\begin{pmatrix}1\\-1\end{pmatrix},\qquad \mathbf h=\begin{pmatrix}1\\0\end{pmatrix}.$$

### 5.2 The entire network in one equation

$$\boxed{\hat y=\mathbf v^T\operatorname{ReLU}(W\mathbf x+\mathbf b)+c.}$$

With our numbers, this is

$$\begin{aligned}\hat y&=\begin{pmatrix}\tfrac12&\tfrac12\end{pmatrix}\operatorname{ReLU}\left(\begin{pmatrix}1&-1\\-1&1\end{pmatrix}\begin{pmatrix}2\\1\end{pmatrix}+\begin{pmatrix}0\\0\end{pmatrix}\right)+0\\[5pt]&=\begin{pmatrix}\tfrac12&\tfrac12\end{pmatrix}\operatorname{ReLU}\left(\begin{pmatrix}1\\-1\end{pmatrix}\right)\\[5pt]&=\begin{pmatrix}\tfrac12&\tfrac12\end{pmatrix}\begin{pmatrix}1\\0\end{pmatrix}=\boxed{\tfrac12}.\end{aligned}$$

This is exactly the same forward pass we performed neuron by neuron, just written more efficiently.

### 5.3 Why training is an optimization problem

| Parameter | Dimensions | Number of trainable values |
|---|---|---:|
| Hidden weights $W$ | $2\times2$ | 4 |
| Hidden biases $\mathbf b$ | $2\times1$ | 2 |
| Output weights $\mathbf v$ | $2\times1$ | 2 |
| Output bias $c$ | Scalar | 1 |
| **Total** | | **9** |

Collect these values into a parameter vector:

$$\boldsymbol\theta=(w_{11},w_{12},b_1,w_{21},w_{22},b_2,v_1,v_2,c)^T\in\mathbb R^9.$$

Every possible assignment of weights and biases is a point in nine-dimensional parameter space. Once we define a loss function, training becomes the problem of finding a point in this space that makes the loss small. The nine-dimensional parameter space is different from the two-dimensional input space or the two-dimensional hidden feature space.

# Part II — Representing functions with neural networks

## 6. The XOR problem

XOR (exclusive OR) is a function of two binary inputs. It returns 1 when they differ, and 0 when they are the same:

$$\operatorname{XOR}(x_1,x_2)=\begin{cases}1,&x_1\ne x_2,\\0,&x_1=x_2,\end{cases}\quad x_1,x_2\in\{0,1\}.$$

| $x_1$ | $x_2$ | Target $y$ |
|---:|---:|---:|
| 0 | 0 | 0 |
| 0 | 1 | 1 |
| 1 | 0 | 1 |
| 1 | 1 | 0 |

### 6.1 Why XOR is not linearly separable

<!--FIG:xor_original-->

In the plot, each point is a pair of inputs, not a predicted output. The horizontal coordinate is $x_1$, the vertical coordinate is $x_2$, and the marker distinguishes the target class. Hollow points have target 0; filled points have target 1.

A linear classifier tries to place a straight decision boundary between the classes, assigning one side of the line to class 0 and the other to class 1. For XOR the two classes occupy opposite corners of a square. Any straight line that separates one corner from the opposite class fails to separate the other corner of the same class. More formally, the line segments connecting the two class-0 points and the two class-1 points intersect at $(1/2,1/2)$; they cannot lie in opposite open half-planes.

That is what **not linearly separable** means: no single straight line can correctly divide all four points into their target classes. The dashed diagonals are guides connecting members of each class, not candidate decision boundaries.

### 6.2 The algebraic contradiction

Suppose we want a single affine function to produce the exact XOR values:

$$f(x_1,x_2)=w_1x_1+w_2x_2+b.$$

The first three entries of the truth table force the coefficients:

$$\begin{aligned}f(0,0)=0&\implies b=0,\\f(1,0)=1&\implies w_1=1,\\f(0,1)=1&\implies w_2=1.\end{aligned}$$

But these choices force $f(1,1)=1+1+0=2$, whereas XOR requires $f(1,1)=0$. This contradiction proves no single affine function can represent all four values exactly.

A single neuron with a monotonic activation and one classification threshold cannot classify XOR perfectly either: thresholding a monotonic transformation of an affine expression still yields an affine decision boundary (or a constant classifier). The algebraic contradiction is about exact function values; the geometric argument is about classification. Both motivate a nonlinear hidden layer.

## 7. Representing XOR with our network

Recall the hidden neurons we designed:

$$h_1=\operatorname{ReLU}(x_1-x_2),\qquad h_2=\operatorname{ReLU}(x_2-x_1).$$

| Original inputs | $h_1$ | $h_2$ | Target $y$ |
|---|---:|---:|---:|
| (0,0) | 0 | 0 | 0 |
| (0,1) | 0 | 1 | 1 |
| (1,0) | 1 | 0 | 1 |
| (1,1) | 0 | 0 | 0 |

<!--FIG:xor_transform-->

The hidden feature space has coordinates $h_1,h_2$ rather than $x_1,x_2$. Both equal-input cases now map to the origin, while each unequal-input case maps to a different positive axis. The information needed to compute XOR is readily available to the output neuron: exactly one hidden activation equals 1 when the target is 1, and both are zero otherwise.

In the new space, the line $h_1+h_2=1/2$ separates the two classes. Its intercepts are $(1/2,0)$ and $(0,1/2)$. The origin lies below this threshold, and both class-1 points lie above it.

To represent the exact numerical XOR values, change the output weights to $v_1=v_2=1$ and keep $c=0$. Then

$$\boxed{\hat y=h_1+h_2=|x_1-x_2|=\operatorname{XOR}(x_1,x_2)}$$

for binary inputs. For general real inputs, the sum is the absolute difference, not a binary XOR operation.

### 7.1 Representation versus learning

We have demonstrated that a network **can represent** XOR, but we chose the parameters by hand. We have not yet shown that a network can discover them through training. The exact XOR parameters are a demonstration of representational capacity. We now return to the initial output weights of one-half, so that our model has a nonzero prediction error to learn from.

Three distinct components make learning possible:

| Component | Role |
|---|---|
| Loss function | Measures the prediction error |
| Backpropagation | Computes how the loss depends on the parameters |
| Gradient descent | Uses those gradients to update the parameters |

# Part III — Measuring prediction error

## 8. Constructing a loss function

### 8.1 One training example

Return to the original network with $v_1=v_2=1/2$, $c=0$, and the same hidden weights and biases. We now choose a **binary training input** so that XOR provides a known target (response variable):

$$\mathbf x=\begin{pmatrix}1\\0\end{pmatrix},\qquad y=1.$$

The earlier input $(2,1)$ illustrated forward propagation with general numerical inputs; this new pair is part of the XOR training dataset. Both happen to have a difference of 1, so the hidden activations and prediction are the same:

$$\mathbf z=\begin{pmatrix}1\\-1\end{pmatrix},\quad \mathbf h=\begin{pmatrix}1\\0\end{pmatrix},\quad \hat y=\tfrac12(1)+\tfrac12(0)+0=\tfrac12.$$

The target is 1 but our network predicts one-half. We need a numerical measure of this discrepancy.

### 8.2 Squared-error loss

Define a single-example loss

$$\boxed{L=\tfrac12(\hat y-y)^2.}$$

Squaring the difference ensures a nonnegative loss whether the prediction is above or below the target. The factor of one-half makes the derivative simpler. (For classification, cross-entropy is common, but squared error is convenient for this hand calculation.)

$$L=\tfrac12(\tfrac12-1)^2=\tfrac12(-\tfrac12)^2=\boxed{\tfrac18=0.125}.$$

### 8.3 Differentiate the loss

Holding the target fixed and differentiating with respect to the prediction,

$$\frac{\partial L}{\partial\hat y}=\tfrac12\cdot2(\hat y-y)=\hat y-y=-\tfrac12.$$

<!--FIG:loss-->

The derivative is the slope of the loss as a function of the prediction. Its negative sign says that increasing the prediction slightly at this point decreases the loss. Its magnitude tells us how strongly the loss responds locally to a change in prediction.

### 8.4 Interpret the derivative using Taylor's theorem

For a small change $\Delta\hat y$, the first-order Taylor approximation gives

$$\boxed{\Delta L\approx\frac{\partial L}{\partial\hat y}\,\Delta\hat y=-\tfrac12\Delta\hat y.}$$

If we increase the prediction by 0.01, the estimated loss change is $-0.005$ and the estimated new loss is $0.120$. The exact new loss is $\tfrac12(0.51-1)^2=0.12005$.

For this quadratic, the exact change contains an extra term $\tfrac12(\Delta\hat y)^2$; the first-order approximation ignores it. This is why the approximation is accurate for small changes but not necessarily for large ones.

### 8.5 The fundamental training problem

We cannot directly adjust the prediction as a trainable parameter. It is a function of our weights and biases:

$$\hat y=\mathbf v^T\operatorname{ReLU}(W\mathbf x+\mathbf b)+c.$$

To change the prediction, we must adjust these parameters. In particular, we need partial derivatives such as $\partial L/\partial w_{11}$ and $\partial L/\partial b_1$ so that we can estimate the effect of changing each parameter. This is the purpose of backpropagation.

# Part IV — Backpropagation

## 9. The mathematical foundation

Backpropagation is an efficient method of calculating the derivatives of a loss with respect to the parameters of a network. It applies the chain rule repeatedly, reusing intermediate derivatives rather than recomputing them for every parameter.

If $f(x)=g(h(x))$, the chain rule gives

$$\frac{df}{dx}=\frac{dg}{dh}\frac{dh}{dx}.$$

A neural network is a composition of functions, so the same idea applies at every stage. We want to work backward from the loss to the parameters that produced it.

### 9.1 The computational graph

<!--FIG:computational-->

During the **forward pass**, we calculate values: the pre-activations, activations, prediction and loss. During the **backward pass**, we calculate sensitivities using those values. A derivative is propagated by multiplying by the local derivative of each operation along its path. When several paths depend on the same quantity, their derivative contributions are added. This is reverse-mode automatic differentiation applied to a neural network.

## 10. Backpropagation through the output layer

We begin with

$$\hat y=v_1h_1+v_2h_2+c,\qquad \frac{\partial L}{\partial\hat y}=-\tfrac12.$$

### 10.1 First output weight

$$\begin{aligned}\frac{\partial L}{\partial v_1}&=\frac{\partial L}{\partial\hat y}\frac{\partial\hat y}{\partial v_1}\\&=(\hat y-y)h_1\\&=(-\tfrac12)(1)=\boxed{-\tfrac12}.\end{aligned}$$

Why multiply by $h_1$? Increasing $v_1$ changes the prediction by an amount proportional to the activation it multiplies. Here $h_1=1$, so a small increase in $v_1$ increases the prediction and locally reduces the loss.

### 10.2 Second output weight

$$\frac{\partial L}{\partial v_2}=(\hat y-y)h_2=(-\tfrac12)(0)=0.$$

Since $h_2=0$, changing $v_2$ alone has no effect on this example's prediction. This explains the zero gradient even though the network has a prediction error.

### 10.3 Output bias

$$\frac{\partial L}{\partial c}=\frac{\partial L}{\partial\hat y}\frac{\partial\hat y}{\partial c}=(\hat y-y)(1)=-\tfrac12.$$

The bias directly shifts the prediction, so it does not depend on whether either hidden neuron is active.

| Parameter | General derivative | Numerical value |
|---|---|---:|
| $v_1$ | $(\hat y-y)h_1$ | $-1/2$ |
| $v_2$ | $(\hat y-y)h_2$ | 0 |
| $c$ | $\hat y-y$ | $-1/2$ |

## 11. Backpropagating into the hidden layer

### 11.1 The derivative of ReLU

Recall the piecewise definition of ReLU. Its derivative is

$$\boxed{\operatorname{ReLU}'(z)=\begin{cases}0,&z<0,\\1,&z>0.\end{cases}}$$

At $z=0$, the left-hand slope is 0 and the right-hand slope is 1, so the ordinary derivative does not exist. Implementations commonly choose the subgradient value 0 at that point. We use this convention if a training example lands exactly at zero.

<!--FIG:relu_derivative-->

What does it mean that a neuron is active? For the ReLU neuron in this lesson, **active** means its pre-activation is positive. It is then on the sloped part of the graph, where $h=z$. A small increase in $z$ produces the same increase in $h$ (as long as the change does not cross zero). For a negative pre-activation, the neuron is inactive: it lies on the flat portion, so its output stays zero for sufficiently small changes in $z$.

In our training example, $z_1=1$ and $z_2=-1$:

| | Neuron 1 | Neuron 2 |
|---|---:|---:|
| Pre-activation $z_i$ | 1 | −1 |
| Activation $h_i$ | 1 | 0 |
| Local ReLU derivative | 1 | 0 |
| Example small increase in $z_i$ | 1 → 1.01 | −1 → −0.99 |
| Effect on $h_i$ | 1 → 1.01 | 0 → 0 |

ReLU acts like a gate during backpropagation: its derivative either passes the incoming gradient through unchanged or multiplies it by zero. The fact that a neuron has a zero gradient on one example does not mean it will have zero gradient on all examples.

## 12. Backpropagation through the first hidden neuron

To see how the first pre-activation influences the loss, follow the path $z_1\to h_1\to\hat y\to L$ and multiply its local derivatives:

$$\boxed{\frac{\partial L}{\partial z_1}=\frac{\partial L}{\partial\hat y}\frac{\partial\hat y}{\partial h_1}\frac{\partial h_1}{\partial z_1}.}$$

The three factors are:

1. **Loss sensitivity:** $\partial L/\partial\hat y=\hat y-y=-1/2$.
2. **Output weight:** $\partial\hat y/\partial h_1=v_1=1/2$.
3. **ReLU slope:** $\partial h_1/\partial z_1=\operatorname{ReLU}'(1)=1$.

<!--FIG:chain-->

Therefore,

$$\frac{\partial L}{\partial z_1}=(-\tfrac12)(\tfrac12)(1)=\boxed{-\tfrac14}.$$

The negative one-quarter does not mean that the neuron has a negative output. It means a small increase in its pre-activation reduces the loss at the current parameters. Using a first-order approximation, $\Delta L\approx-\tfrac14\Delta z_1$. For example, increasing $z_1$ by 0.04 while holding other intermediate quantities fixed would reduce the loss by approximately 0.01.

But $z_1$ is itself computed from weights, inputs and a bias. We must continue applying the chain rule to reach the actual trainable parameters.

## 13. Gradients of the first neuron's parameters

Recall

$$z_1=w_{11}x_1+w_{12}x_2+b_1.$$

The local derivatives with respect to the three trainable parameters are $x_1$, $x_2$ and 1 respectively. Applying the chain rule gives

$$\begin{aligned}\frac{\partial L}{\partial w_{11}}&=\frac{\partial L}{\partial z_1}x_1=(-\tfrac14)(1)=-\tfrac14,\\[4pt]\frac{\partial L}{\partial w_{12}}&=\frac{\partial L}{\partial z_1}x_2=(-\tfrac14)(0)=0,\\[4pt]\frac{\partial L}{\partial b_1}&=\frac{\partial L}{\partial z_1}(1)=-\tfrac14.\end{aligned}$$

The first weight changes the weighted sum because $x_1=1$. The second weight has no effect for this example because $x_2=0$. The bias always shifts the pre-activation directly.

### 13.1 A general formula for hidden weights

Combining the chain-rule steps for any hidden weight $w_{ij}$ gives

$$\boxed{\frac{\partial L}{\partial w_{ij}}=(\hat y-y)v_i\operatorname{ReLU}'(z_i)x_j.}$$

| Factor | What it measures |
|---|---|
| $\hat y-y$ | Prediction error (loss derivative) |
| $v_i$ | Influence of hidden activation $i$ on the output |
| $\operatorname{ReLU}'(z_i)$ | Local slope of the activation |
| $x_j$ | Influence of weight $w_{ij}$ on its neuron's pre-activation |

If any factor is zero, the corresponding gradient is zero. For hidden biases the final factor is 1 rather than $x_j$.

## 14. Backpropagation through the second hidden neuron

The second hidden neuron has $z_2=-1$ and $h_2=0$. Its pre-activation is negative, so the local slope of ReLU is zero. Consequently,

$$\frac{\partial L}{\partial z_2}=(\hat y-y)v_2\operatorname{ReLU}'(z_2)=(-\tfrac12)(\tfrac12)(0)=0.$$

Therefore,

$$\frac{\partial L}{\partial w_{21}}=0,\qquad \frac{\partial L}{\partial w_{22}}=0,\qquad \frac{\partial L}{\partial b_2}=0.$$

For this example, the gradients of all parameters associated with the second hidden neuron are zero, including its output weight $v_2$. On a different input, such as $(0,1)$, the second neuron is active and these gradients can be nonzero. If a neuron stays inactive for the entire training distribution and never recovers, it can suffer from the **dying ReLU problem**.

## 15. The complete gradient

| Parameter | Gradient |
|---|---:|
| $w_{11}$ | $-1/4$ |
| $w_{12}$ | 0 |
| $b_1$ | $-1/4$ |
| $w_{21}$ | 0 |
| $w_{22}$ | 0 |
| $b_2$ | 0 |
| $v_1$ | $-1/2$ |
| $v_2$ | 0 |
| $c$ | $-1/2$ |

In our chosen parameter order,

$$\boxed{\nabla_{\boldsymbol\theta} L=(-\tfrac14,0,-\tfrac14,0,0,0,-\tfrac12,0,-\tfrac12)^T.}$$

This vector tells us how sensitive the loss is to small changes in the nine parameters. At a differentiable point, the multivariable first-order Taylor approximation is

$$\Delta L\approx\nabla_{\boldsymbol\theta}L^T\Delta\boldsymbol\theta.$$

The gradient points in the direction of steepest local increase under the usual Euclidean norm. We therefore want to move in the opposite direction. Backpropagation has calculated the gradient; it has **not updated any parameters**.

# Part V — Gradient descent and learning

## 16. Updating the parameters

Gradient descent is an iterative optimization algorithm. For an individual parameter $\theta$, its rule is

$$\boxed{\theta_{\mathrm{new}}=\theta_{\mathrm{old}}-\eta\frac{\partial L}{\partial\theta}.}$$

The learning rate $\eta>0$ (also denoted $\mu$ in the original notes) controls the size of the step. In vector notation,

$$\boxed{\boldsymbol\theta_{\mathrm{new}}=\boldsymbol\theta_{\mathrm{old}}-\eta\nabla_{\boldsymbol\theta}L.}$$

| Derivative | Update |
|---|---|
| Positive | Decrease the parameter |
| Negative | Increase the parameter |
| Zero | Leave it unchanged |

### 16.1 Why move opposite the gradient?

Using the Taylor approximation and choosing $\Delta\boldsymbol\theta=-\eta\nabla L$,

$$\begin{aligned}\Delta L&\approx\nabla L^T(-\eta\nabla L)\\&=-\eta\|\nabla L\|^2\leq0.\end{aligned}$$

This is the first-order explanation for gradient descent. If the gradient is nonzero and the loss is differentiable at the current point, a sufficiently small step in the negative gradient direction reduces the loss. The approximation is local; a large step can overshoot the minimum, and nonconvex networks need not converge to a global optimum.

<!--FIG:learning_rates-->

## 17. One gradient descent update by hand

Choose $\eta=1/4$. For the first hidden weight,

$$w_{11,\mathrm{new}}=1-\tfrac14(-\tfrac14)=1+\tfrac1{16}=\boxed{\tfrac{17}{16}}.$$

For the first hidden bias and output parameters with nonzero gradients,

$$\begin{aligned}b_{1,\mathrm{new}}&=0-\tfrac14(-\tfrac14)=\tfrac1{16},\\v_{1,\mathrm{new}}&=\tfrac12-\tfrac14(-\tfrac12)=\tfrac58,\\c_{\mathrm{new}}&=0-\tfrac14(-\tfrac12)=\tfrac18.\end{aligned}$$

All nine parameter updates are shown below.

| Parameter | Old value | Gradient | New value |
|---|---:|---:|---:|
| $w_{11}$ | 1 | $-1/4$ | $17/16$ |
| $w_{12}$ | −1 | 0 | −1 |
| $b_1$ | 0 | $-1/4$ | $1/16$ |
| $w_{21}$ | −1 | 0 | −1 |
| $w_{22}$ | 1 | 0 | 1 |
| $b_2$ | 0 | 0 | 0 |
| $v_1$ | $1/2$ | $-1/2$ | $5/8$ |
| $v_2$ | $1/2$ | 0 | $1/2$ |
| $c$ | 0 | $-1/2$ | $1/8$ |

We calculate all gradients using the same original parameters, then update the parameters simultaneously. Updating one parameter before computing another gradient would change the point at which the gradient is evaluated and would no longer be this gradient descent step.

Our new network parameters are

$$W_{\mathrm{new}}=\begin{pmatrix}17/16&-1\\-1&1\end{pmatrix},\quad \mathbf b_{\mathrm{new}}=\begin{pmatrix}1/16\\0\end{pmatrix},\quad \mathbf v_{\mathrm{new}}=\begin{pmatrix}5/8\\1/2\end{pmatrix},\quad c_{\mathrm{new}}=1/8.$$

## 18. Verify that learning has occurred

Run the same input $(1,0)$ through the updated network, with target $y=1$.

### 18.1 Recalculate hidden activations

$$\begin{aligned}z_{1,\mathrm{new}}&=\tfrac{17}{16}(1)-1(0)+\tfrac1{16}=\tfrac98,\\z_{2,\mathrm{new}}&=-1(1)+1(0)+0=-1.\end{aligned}$$

Hence $h_{1,\mathrm{new}}=9/8$ and $h_{2,\mathrm{new}}=0$.

### 18.2 Recalculate prediction and loss

$$\begin{aligned}\hat y_{\mathrm{new}}&=\tfrac58(\tfrac98)+\tfrac12(0)+\tfrac18\\&=\tfrac{45}{64}+\tfrac8{64}=\boxed{\tfrac{53}{64}=0.828125}.\end{aligned}$$

$$L_{\mathrm{new}}=\tfrac12(\tfrac{53}{64}-1)^2=\boxed{\tfrac{121}{8192}\approx0.014771}.$$

<!--FIG:results-->

| Quantity | Before | After |
|---|---:|---:|
| Target | 1 | 1 |
| Prediction | 0.5 | 0.828125 |
| Absolute error | 0.5 | 0.171875 |
| Loss | 0.125 | 0.0147705 |

The loss has decreased by approximately 88.18% on this example. We have demonstrated one successful training step entirely by hand. It is evidence that the update improved this example, not that the network has mastered XOR across its entire dataset.

## 19. Experiment: choose the learning rate

Keep the original gradients fixed and vary the learning rate for one update. For this example, the updated prediction can be written explicitly as a function of $\eta$:

$$\begin{aligned}\hat y_{\mathrm{new}}(\eta)&=(\tfrac12+\tfrac\eta2)(1+\tfrac\eta2)+\tfrac\eta2\\&=\tfrac12+\tfrac54\eta+\tfrac14\eta^2,\qquad \eta\geq0.\end{aligned}$$

The new loss is $\tfrac12(\hat y_{\mathrm{new}}(\eta)-1)^2$.

<!--WIDGET:learning-->

Try $\eta=0.37$ and then $\eta=1.0$. Increasing the learning rate initially moves the prediction closer to the target, but a sufficiently large step overshoots it and can increase loss. This experiment recomputes one step from the same starting point; it is not a sequence of repeated gradient descent iterations.

# Part VI — Connecting the example to real machine learning

## 20. Backpropagation in matrix notation

Just as we wrote the entire forward pass using matrices and vectors, we can express the backward pass compactly.

Recall the forward equations:

$$\mathbf z=W\mathbf x+\mathbf b,\quad \mathbf h=\operatorname{ReLU}(\mathbf z),\quad \hat y=\mathbf v^T\mathbf h+c,\quad L=\tfrac12(\hat y-y)^2.$$

Define the scalar output error signal $\delta_{\mathrm{out}}=\hat y-y=-1/2$.

### 20.1 Output gradients

$$\boxed{\nabla_{\mathbf v}L=\delta_{\mathrm{out}}\mathbf h=\begin{pmatrix}-1/2\\0\end{pmatrix},\quad \frac{\partial L}{\partial c}=\delta_{\mathrm{out}}=-\tfrac12.}$$

### 20.2 Hidden error signal

Define $\boldsymbol\delta_h=\nabla_{\mathbf z}L$. Then

$$\boxed{\boldsymbol\delta_h=(\delta_{\mathrm{out}}\mathbf v)\odot\operatorname{ReLU}'(\mathbf z),}$$

where $\odot$ means elementwise multiplication (Hadamard product). It applies the two ReLU slopes separately, rather than mixing them through matrix multiplication.

$$\boldsymbol\delta_h=\begin{pmatrix}-1/4\\-1/4\end{pmatrix}\odot\begin{pmatrix}1\\0\end{pmatrix}=\begin{pmatrix}-1/4\\0\end{pmatrix}.$$

### 20.3 Hidden weight and bias gradients

$$\boxed{\nabla_W L=\boldsymbol\delta_h\mathbf x^T,\qquad \nabla_{\mathbf b}L=\boldsymbol\delta_h.}$$

The first product is an outer product: a $2\times1$ column times a $1\times2$ row produces a $2\times2$ matrix, with one gradient per weight.

$$\nabla_W L=\begin{pmatrix}-1/4\\0\end{pmatrix}\begin{pmatrix}1&0\end{pmatrix}=\begin{pmatrix}-1/4&0\\0&0\end{pmatrix},\quad \nabla_{\mathbf b}L=\begin{pmatrix}-1/4\\0\end{pmatrix}.$$

These are the same derivatives we calculated individually. Matrix notation also explains why matrix multiplication and elementwise operations are so central to neural network computation.

## 21. Training on an entire dataset

The XOR training dataset contains four examples:

$$\mathcal D=\{((0,0),0),((0,1),1),((1,0),1),((1,1),0)\}.$$

For example $i$, define $L_i(\boldsymbol\theta)=\tfrac12(f_{\boldsymbol\theta}(\mathbf x_i)-y_i)^2$. The average dataset loss is

$$\boxed{J(\boldsymbol\theta)=\frac1N\sum_{i=1}^N L_i(\boldsymbol\theta)=\frac1{2N}\sum_{i=1}^N(\hat y_i-y_i)^2.}$$

For XOR, $N=4$. The objective is to find parameters that minimize this loss:

$$\boldsymbol\theta^*\in\underset{\boldsymbol\theta}{\arg\min}\,J(\boldsymbol\theta).$$

This is the nine-dimensional optimization problem we introduced earlier. There may be many minimizing parameter configurations, and gradient descent is not guaranteed to find one from every initialization.

### 21.1 Evaluate the full dataset after one update

| Input | Target | Initial prediction | Updated prediction |
|---|---:|---:|---:|
| (0,0) | 0 | 0 | 0.1640625 |
| (0,1) | 1 | 0.5 | 0.625 |
| (1,0) | 1 | 0.5 | 0.828125 |
| (1,1) | 0 | 0 | 0.203125 |

Although the update improves the trained example, it also worsens the predictions for $(0,0)$ and $(1,1)$. Parameters are shared across examples, so a change that helps one can hurt another. In this particular update the average squared-error loss (with the factor of one-half) decreases from 0.0625 to approximately 0.02979. The entire dataset, rather than one favorable example, is the appropriate basis for measuring training progress.

### 21.2 Types of gradient descent

| Method | Data used for one parameter update |
|---|---|
| Full-batch gradient descent | All training examples |
| Stochastic gradient descent (SGD) | One sampled training example |
| Mini-batch gradient descent | A subset of training examples |

Our hand calculation is a single-example gradient descent step, like one step of SGD. Most large neural networks train using mini-batches to balance computational efficiency and gradient estimation.

## 22. The complete training cycle

<!--FIG:cycle-->

Initialize parameters once; then repeatedly perform a forward pass, calculate a loss, backpropagate gradients and update parameters. An **epoch** is one complete traversal of the training dataset. Many epochs may be needed, and validation on held-out data is generally used to assess performance beyond the training set. For the tiny XOR example, all four possible binary inputs already form the full domain.

# Part VII — Implementing everything from scratch

## 23. Python implementation using NumPy

The following code translates the hand calculation directly into NumPy. No automatic differentiation or machine learning framework is used. It initializes all nine parameters, calculates all gradients before updating them, and verifies the new prediction and loss.

```python
import numpy as np

# Initialize the network (all nine trainable parameters)
W = np.array([[1.0, -1.0], [-1.0, 1.0]])
b = np.array([0.0, 0.0])
v = np.array([0.5, 0.5])
c = 0.0

# One training example and the learning rate
x = np.array([1.0, 0.0])
y = 1.0
eta = 0.25

def relu(z):
    return np.maximum(0, z)

def relu_derivative(z):
    # Choose zero at the nondifferentiable point z = 0.
    return (z > 0).astype(float)

# 1. Forward pass
z = W @ x + b
h = relu(z)
y_hat = v @ h + c
loss = 0.5 * (y_hat - y)**2
print('Initial prediction:', y_hat)
print('Initial loss:', loss)

# 2. Backpropagation (all gradients use the original parameters)
delta_out = y_hat - y
dv = delta_out * h
dc = delta_out
delta_h = delta_out * v * relu_derivative(z)
dW = np.outer(delta_h, x)
db = delta_h

# 3. Gradient descent
W = W - eta * dW
b = b - eta * db
v = v - eta * dv
c = c - eta * dc

# 4. Verify the updated network
z_new = W @ x + b
h_new = relu(z_new)
y_hat_new = v @ h_new + c
loss_new = 0.5 * (y_hat_new - y)**2
print('Updated prediction:', y_hat_new)
print('Updated loss:', loss_new)
```

Expected output:

```text
Initial prediction: 0.5
Initial loss: 0.125
Updated prediction: 0.828125
Updated loss: 0.0147705078125
```

| Python operation | Mathematical meaning |
|---|---|
| `W @ x + b` | $W\mathbf x+\mathbf b$ |
| `np.maximum(0, z)` | $\operatorname{ReLU}(\mathbf z)$ |
| `v @ h + c` | $\mathbf v^T\mathbf h+c$ |
| `y_hat - y` | $\partial L/\partial\hat y$ |
| `delta_out * h` | $\nabla_{\mathbf v}L$ |
| `np.outer(delta_h, x)` | $\nabla_W L$ |
| `W - eta * dW` | Gradient descent |

NumPy stores one-dimensional arrays without an explicit row or column orientation. The dot product `v @ h` and the outer product `np.outer(delta_h, x)` nevertheless implement exactly the mathematical operations derived earlier.

# Part VIII — Mathematical reference sheet

## 24. Essential equations

### Forward propagation

$$\mathbf z=W\mathbf x+\mathbf b,\quad \mathbf h=\phi(\mathbf z),\quad \hat y=\mathbf v^T\mathbf h+c.$$

### Loss

$$L=\tfrac12(\hat y-y)^2.$$

### Backpropagation: output layer

$$\delta_{\mathrm{out}}=\hat y-y,\qquad \nabla_{\mathbf v}L=\delta_{\mathrm{out}}\mathbf h,\qquad \frac{\partial L}{\partial c}=\delta_{\mathrm{out}}.$$

### Backpropagation: hidden layer

$$\boldsymbol\delta_h=(\delta_{\mathrm{out}}\mathbf v)\odot\phi'(\mathbf z),\qquad \nabla_W L=\boldsymbol\delta_h\mathbf x^T,\qquad \nabla_{\mathbf b}L=\boldsymbol\delta_h.$$

### Gradient descent

$$\begin{aligned}W&\leftarrow W-\eta\nabla_W L,\\\mathbf b&\leftarrow\mathbf b-\eta\nabla_{\mathbf b}L,\\\mathbf v&\leftarrow\mathbf v-\eta\nabla_{\mathbf v}L,\\c&\leftarrow c-\eta\frac{\partial L}{\partial c}.\end{aligned}$$

## 25. Important terminology

| Term | Definition |
|---|---|
| Neuron | Computational unit applying an activation to a weighted sum plus bias |
| Weight | Parameter controlling an input's contribution |
| Bias | Parameter shifting a pre-activation or prediction |
| Pre-activation | Weighted sum plus bias, before the activation |
| Activation | Output of an activation function |
| Hidden layer | Intermediate transformation between input and output |
| Forward pass | Computing a prediction from inputs |
| Target | Desired or observed output associated with an example |
| Loss | Numerical measure of prediction error |
| Gradient | Vector of partial derivatives of a scalar function |
| Backpropagation | Efficient calculation of gradients through composed functions |
| Gradient descent | Optimization algorithm that updates parameters in the negative gradient direction |
| Learning rate | Scaling factor controlling the size of a gradient step |
| Feature extraction | Transformation into useful internal representations |
| Epoch | One complete traversal of the training dataset |
| Inference | Using a network to produce predictions without training it |
| Parameter | Trainable quantity, such as a weight or bias |
| Hyperparameter | Configuration choice, such as the learning rate or number of layers |

# Part IX — Practice problems

Try these without looking at the solutions. Each reinforces a step of the hand calculation.

## Problem 1 — Individual neuron

Let $w_1=2$, $w_2=-3$, $b=1$, $x_1=4$ and $x_2=2$. Find $z$ and $h$ with ReLU, and derive the condition for a positive activation.

<details><summary>Solution</summary>

$z=2(4)-3(2)+1=3$ and $h=3$. The activation is positive when $2x_1-3x_2+1>0$, equivalently $x_1>(3x_2-1)/2$.

</details>

## Problem 2 — Forward propagation

Given

$$W=\begin{pmatrix}2&-1\\-1&2\end{pmatrix},\quad \mathbf b=\begin{pmatrix}0\\-1\end{pmatrix},\quad \mathbf v=\begin{pmatrix}1/2\\1\end{pmatrix},\quad c=0,$$

perform a forward pass for $\mathbf x=(2,1)^T$.

<details><summary>Solution</summary>

$\mathbf z=(3,-1)^T$, $\mathbf h=(3,0)^T$, and $\hat y=3/2$.

</details>

## Problem 3 — Loss and derivatives

If $\hat y=0.8$ and $y=1$, calculate the half-squared-error loss and its derivative with respect to the prediction. Would increasing the prediction slightly help?

<details><summary>Solution</summary>

$L=0.5(-0.2)^2=0.02$ and $\partial L/\partial\hat y=-0.2$. A small increase in the prediction reduces loss.

</details>

## Problem 4 — Complete backpropagation

Return to the original network with $W=\begin{pmatrix}1&-1\\-1&1\end{pmatrix}$, zero biases and both output weights equal to $1/2$. Train on $\mathbf x=(0,1)^T$ with target $y=1$ instead of $(1,0)^T$.

Calculate the forward pass, loss, all parameter gradients, updated parameters for $\eta=1/4$, and the new loss.

<details><summary>Solution</summary>

$$\mathbf z=(-1,1)^T,\quad \mathbf h=(0,1)^T,\quad \hat y=1/2,\quad L=1/8.$$

$$\nabla_{\mathbf v}L=(0,-1/2)^T,\quad \partial L/\partial c=-1/2,$$

$$\nabla_W L=\begin{pmatrix}0&0\\0&-1/4\end{pmatrix},\qquad \nabla_{\mathbf b}L=(0,-1/4)^T.$$

$$W_{\mathrm{new}}=\begin{pmatrix}1&-1\\-1&17/16\end{pmatrix},\quad \mathbf b_{\mathrm{new}}=(0,1/16)^T,\quad \mathbf v_{\mathrm{new}}=(1/2,5/8)^T,\quad c_{\mathrm{new}}=1/8.$$

By symmetry, the new prediction is $53/64$ and the new loss is $121/8192$. The second neuron, not the first, is the active one in this example.

</details>

## Problem 5 — Conceptual understanding

1. Why would stacking only affine layers fail to expand the class of functions the network can represent?
2. Why does a negative gradient result in an increase in the corresponding parameter?
3. Why does an inactive ReLU block backpropagation for a particular example?
4. Does a zero gradient on one example imply that a parameter never changes?
5. Which operation computes gradients, and which actually updates parameters?
6. Does improving one training example guarantee improvement on every example?

<details><summary>Solutions</summary>

1. The composition of affine functions is affine.
2. Gradient descent subtracts the gradient, so subtracting a negative number increases the parameter.
3. A strictly negative pre-activation is on a flat portion of ReLU, giving local derivative zero.
4. No. Other examples may have nonzero gradients for that parameter.
5. Backpropagation computes gradients; gradient descent updates parameters.
6. No. Shared parameters can affect examples differently.

</details>

## Where to go next

The natural continuation is to implement a full XOR training loop from randomly initialized parameters, examine how the average loss changes across epochs, and compare initialization choices and learning rates. From there, the same principles extend to deeper networks, classification losses, more sophisticated optimizers, embeddings, and attention-based architectures.

The central lesson is that a neural network is a parameterized composition of functions. Training is an optimization problem: compute the prediction, measure the loss, calculate its derivatives, and update the parameters. The tiny example makes each of those operations visible.
