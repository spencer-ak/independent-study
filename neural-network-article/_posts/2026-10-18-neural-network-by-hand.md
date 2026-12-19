---
title: "A Neural Network by Hand: Reading a 2×2 Image"
description: "Four pixels, two hidden neurons, and one learning step. Derive a tiny image classifier from first principles, with every gradient worked out in exact fractions."
date: 2026-10-18 09:00:00 -0400
last_modified_at: 2026-10-19 09:00:00 -0400
categories: [Machine Learning, Mathematical Foundations]
tags: [neural-networks, image-classification, backpropagation, gradient-descent, tutorial]
math: true
mermaid: true
toc: true
comments: false
---

Look at a short black line on a white background. Is it horizontal or vertical? You can answer almost without thinking. A computer, however, receives numbers—not the idea of a line.

Let us make that gap small enough to cross by hand. Our entire image will contain **four pixels**. Our entire dataset will contain four images. We will build a neural network that reads those pixels, produces a score, and changes its parameters after seeing an error.

![Four binary images: a black top row and a black bottom row are horizontal, with target 1; a black left column and a black right column are vertical, with target 0. The pixel-position key reads x1, x2 across the top and x3, x4 across the bottom.](/assets/img/neural-network-by-hand/image-dataset-light.svg){: width="1000" height="820" .light }
![Four binary images: a black top row and a black bottom row are horizontal, with target 1; a black left column and a black right column are vertical, with target 0. The pixel-position key reads x1, x2 across the top and x3, x4 across the bottom.](/assets/img/neural-network-by-hand/image-dataset-dark.svg){: width="1000" height="820" .dark }
_Figure 1. Our complete training set. Black means 1 and white means 0, in either display theme. Moving a line to the other row or column does not change its orientation._

The goal is not to build a useful vision system from four examples. It is to understand **how a prediction depends on weights, and how an error tells us which weights to change**. The same local calculations appear in much larger networks.

> **Reading guide.** You need arithmetic with fractions and elementary algebra. We introduce derivatives when we need them. Sections 1–9 complete one learning step; Section 10 explains repeated training. Matrices, alternative output activations, and Python are optional appendices.
{: .prompt-info }

Keep two questions separate throughout: *Can this architecture represent the answer?* and *What does a particular training step do?* We will answer both, but they are not the same question.

## 1. From an image to four numbers

We encode a black pixel as 1 and a white pixel as 0. Name the positions by reading across the top row, then across the bottom row:

$$
I=\begin{bmatrix}x_1&x_2\\x_3&x_4\end{bmatrix}
\quad\longrightarrow\quad
x=(x_1,x_2,x_3,x_4).
$$

This operation is called **flattening**. It changes how we list the pixels, not their values. The order must stay the same for every example: the network's first input always refers to the top-left pixel.

For the top horizontal line,

$$
I=\begin{bmatrix}1&1\\0&0\end{bmatrix},
\qquad x=(1,1,0,0),\qquad y=1.
$$

The target $$y$$ is the answer supplied with the image. We choose **horizontal = 1** and **vertical = 0**. These are class labels, not brightness measurements; a vertical image still contains two black pixels.

### What information matters?

Counting black pixels will not work: every image contains exactly two. The arrangement is what distinguishes the classes. A useful observation is that a horizontal line makes one row darker than the other, whereas a vertical line distributes its black pixels equally between the two rows.

That suggests comparing the rows. Before building such a comparison into a hidden layer, let us see why a single weighted score is insufficient.

> **The scope of the task.** Four binary pixels permit $$2^4=16$$ images. We have labeled only the four straight-line images in Figure 1. Blank images, diagonals, isolated pixels, and other patterns are not additional vertical examples. Their correct labels have not been defined.
{: .prompt-warning }

## 2. Why one weighted score is not enough

Suppose our classifier calculates

$$
s(x)=a_1x_1+a_2x_2+a_3x_3+a_4x_4+b
$$

and predicts horizontal when $$s(x)>0$$, vertical otherwise. This is an **affine score**: a weighted sum plus an offset. Any fixed decision threshold can be moved into $$b$$, so choosing zero as the threshold is not a restriction.

For the two horizontal images, we would need

$$
a_1+a_2+b>0,\qquad a_3+a_4+b>0.
$$

Adding those inequalities gives

$$
a_1+a_2+a_3+a_4+2b>0.
$$

But the left and right vertical images require

$$
a_1+a_3+b\leq0,\qquad a_2+a_4+b\leq0.
$$

Adding these gives

$$
a_1+a_2+a_3+a_4+2b\leq0.
$$

The same quantity cannot satisfy both conditions. **No choice of these five parameters separates all four images.**

The obstacle is not that we have too few training iterations. It is that this form of function cannot express the decision. We need to transform the pixels into a different representation.

## 3. A neuron can detect a row imbalance

A neuron first calculates a weighted sum and then applies a function:

$$
z=w_1x_1+w_2x_2+w_3x_3+w_4x_4+b,
\qquad h=\phi(z).
$$

The $$w_i$$ are **weights**. The **bias** $$b$$ is an adjustable offset. We call $$z$$ the *pre-activation* and $$h$$ the *activation*, because both values will be useful when we differentiate the calculation.

### Weights as a small image filter

Choose the weights

$$
(w_1,w_2,w_3,w_4)
=\left(\tfrac12,\tfrac12,-\tfrac12,-\tfrac12\right),
\qquad b=0.
$$

The resulting pre-activation is

$$
r=\frac{x_1+x_2-x_3-x_4}{2}.
$$

This is the average brightness of the top row minus that of the bottom row, with “brightness” here meaning the numerical ink value. More simply: it is a **row-ink contrast**. It equals 1 for the top horizontal image, −1 for the bottom horizontal image, and 0 for either vertical image.

The weights can themselves be arranged as a small grid:

$$
\begin{bmatrix}
+\tfrac12&+\tfrac12\\
-\tfrac12&-\tfrac12
\end{bmatrix}.
$$

The positive entries add evidence from the top row; the negative entries subtract evidence from the bottom row. This is an interpretation of these particular starting weights, not a guarantee that every learned weight has a simple meaning. Our network is fully connected; we are not yet introducing convolution or weight sharing.

### ReLU keeps one direction of contrast

Use the rectified linear unit:

$$
\operatorname{ReLU}(z)=\max(0,z)
=\begin{cases}0,&z\leq0,\\z,&z>0.\end{cases}
$$

A neuron computing $$h_1=\operatorname{ReLU}(r)$$ responds to a darker top row but ignores a darker bottom row. A second neuron can look in the opposite direction:

$$
h_1=\operatorname{ReLU}(r),\qquad
h_2=\operatorname{ReLU}(-r).
$$

Now the top line activates the first neuron, the bottom line activates the second, and neither vertical line activates either one. Adding the hidden activations gives

$$
h_1+h_2=|r|.
$$

On our four images, that is exactly the desired target.

![In the upper panel, horizontal images lie at opposite ends of the row-contrast axis and vertical images at opposite ends of the column-contrast axis. In the lower panel, the horizontal images map to hidden coordinates (1,0) and (0,1), while both vertical images map to (0,0); a line separates the classes.](/assets/img/neural-network-by-hand/image-features-light.svg){: width="900" height="1200" .light }
![In the upper panel, horizontal images lie at opposite ends of the row-contrast axis and vertical images at opposite ends of the column-contrast axis. In the lower panel, the horizontal images map to hidden coordinates (1,0) and (0,1), while both vertical images map to (0,0); a line separates the classes.](/assets/img/neural-network-by-hand/image-features-dark.svg){: width="900" height="1200" .dark }
_Figure 2. A change of representation. The upper panel projects the four-pixel inputs onto row contrast $$r$$ and column contrast $$q=(x_1+x_3-x_2-x_4)/2$$. The network does not receive $$r$$ and $$q$$ as precomputed inputs; its weights act directly on the four pixels. In hidden space, the two vertical examples overlap at the origin._

### What the bias and nonlinearity contribute

With a bias, the first neuron becomes $$h_1=\max(0,r+b_1)$$. A negative bias requires stronger top-row contrast before the neuron responds. A positive bias lets it respond even when that contrast is slightly negative. The bias moves the activation threshold.

ReLU is essential to this construction. Two affine layers without a nonlinear operation between them collapse to another affine layer:

$$
W_2(W_1x+b_1)+b_2
=(W_2W_1)x+(W_2b_1+b_2).
$$

Stacking those layers would not escape the contradiction in Section 2. ReLU introduces the bend that lets us respond to either sign of row contrast.

## 4. The network we will actually train

We now turn the hand-designed representation into a trainable model. Each hidden neuron has four incoming weights and its own bias:

$$
\begin{aligned}
z_1&=w_{11}x_1+w_{12}x_2+w_{13}x_3+w_{14}x_4+b_1,\\
z_2&=w_{21}x_1+w_{22}x_2+w_{23}x_3+w_{24}x_4+b_2,\\
h_1&=\operatorname{ReLU}(z_1),\qquad
h_2=\operatorname{ReLU}(z_2),\\
\hat y&=v_1h_1+v_2h_2+c.
\end{aligned}
$$

In $$w_{ji}$$, $$j$$ names the receiving hidden neuron and $$i$$ names the source pixel. Thus $$w_{12}$$ connects the top-right pixel to hidden neuron 1. The output weights are $$v_1,v_2$$, and the output bias is $$c$$.

![A fully connected neural network with four pixel inputs x1 through x4, two ReLU hidden neurons h1 and h2, and one identity-output score y hat. Each pixel connects to both hidden neurons, and both hidden neurons connect to the output.](/assets/img/neural-network-by-hand/image-network-light.svg){: width="1100" height="700" .light }
![A fully connected neural network with four pixel inputs x1 through x4, two ReLU hidden neurons h1 and h2, and one identity-output score y hat. Each pixel connects to both hidden neurons, and both hidden neurons connect to the output.](/assets/img/neural-network-by-hand/image-network-dark.svg){: width="1100" height="700" .dark }
_Figure 3. Four inputs → two hidden neurons → one output. There are eight input-to-hidden weights, two hidden biases, two output weights, and one output bias: **13 trainable parameters**. The pixels and activations are values, not additional parameters._

### A deliberately simple starting point

Initialize the incoming weights to the two opposite row comparisons:

$$
\begin{aligned}
(w_{11},w_{12},w_{13},w_{14})
&=(\tfrac12,\tfrac12,-\tfrac12,-\tfrac12),\\
(w_{21},w_{22},w_{23},w_{24})
&=(-\tfrac12,-\tfrac12,\tfrac12,\tfrac12),\\
b_1&=b_2=c=0,\qquad v_1=v_2=\tfrac12.
\end{aligned}
$$

The initial score is therefore

$$
\hat y=\tfrac12(h_1+h_2)=\tfrac12|r|.
$$

The hat marks a prediction: $$\hat y$$ comes from the network, while $$y$$ comes from the labeled data.

We already know that changing both output weights to 1 would reproduce all four targets. Instead, we start them at $$1/2$$ to leave an error that we can differentiate. **All 13 parameters may change during training**, including the incoming weights we selected by hand.

> **Representation is not training.** We chose useful initial features to keep the arithmetic readable. We are not claiming that random initialization has learned an image detector. The training step below demonstrates how the loss changes the parameters from this specified starting point.
{: .prompt-info }

The output uses the **identity activation**: it returns its weighted sum directly. The result is a score, not a probability constrained to $$[0,1]$$. For the four-image task, we can later classify a score above $$1/2$$ as horizontal and any other score as vertical. That decision rule is separate from the numerical error used for learning.

## 5. Follow one image through the network

Use the top horizontal image:

$$
x=(1,1,0,0),\qquad y=1.
$$

A **forward pass** follows the dependencies: weighted sums, then hidden activations, then the output.

For hidden neuron 1,

$$
\begin{aligned}
z_1&=(\tfrac12)(1)+(\tfrac12)(1)
+(-\tfrac12)(0)+(-\tfrac12)(0)+0=1,\\
h_1&=\operatorname{ReLU}(1)=1.
\end{aligned}
$$

For hidden neuron 2,

$$
\begin{aligned}
z_2&=(-\tfrac12)(1)+(-\tfrac12)(1)
+(\tfrac12)(0)+(\tfrac12)(0)+0=-1,\\
h_2&=\operatorname{ReLU}(-1)=0.
\end{aligned}
$$

At the output,

$$
\hat y=(\tfrac12)(1)+(\tfrac12)(0)+0=\tfrac12.
$$

We predict too small a score: the target is 1. Save $$z_1,z_2,h_1,h_2,\hat y$$; the backward pass reuses these same values.

### Turn the error into a loss

Define the loss for one example by

$$
L=\frac12(\hat y-y)^2.
$$

The residual is $$\hat y-y=-1/2$$, so

$$
L=\frac12\left(-\frac12\right)^2=\frac18.
$$

Squaring gives a nonnegative error measure and penalizes large deviations more strongly. The factor $$1/2$$ is a convenience: it cancels the 2 from differentiating a square. It also scales the gradient, so it must remain consistent with our learning rate.

A loss tells us *how wrong* the prediction is. To learn, we need to ask *which parameter changes would reduce it*.

## 6. A derivative asks what a small change would do

Let $$\theta$$ be one parameter and change it by a small amount $$\varepsilon$$. At a differentiable point,

$$
L(\theta+\varepsilon)
\approx L(\theta)+\frac{\partial L}{\partial\theta}\varepsilon.
$$

The partial derivative is a **local sensitivity**. A positive derivative means that a small increase in the parameter tends to increase the loss; a negative derivative means it tends to decrease the loss. We hold other independent parameters fixed, but intermediate values that depend on $$\theta$$ still change.

The collection of parameter derivatives is the **gradient**. Three elementary rules do much of the work:

| Operation | Local derivative |
|---|---|
| $$s=a+b$$ | $$\partial s/\partial a=1$$ |
| $$p=ab$$ | $$\partial p/\partial a=b$$ |
| $$q=\tfrac12 e^2$$ | $$dq/de=e$$ |

For example, changing $$w_{11}$$ changes the term $$w_{11}x_1$$ at rate $$x_1$$. Since the current top-left pixel is 1, the local multiplier is 1. If that pixel were 0, changing its incoming weight would not change this weighted sum.

### The chain rule follows the connections

The influence of $$w_{11}$$ travels along a sequence:

```mermaid
flowchart LR
    W["weight w₁₁"] --> Z["weighted sum z₁"]
    Z --> H["activation h₁"]
    H --> P["score ŷ"]
    P --> E["loss L"]
```

The chain rule multiplies the local sensitivities along that path:

$$
\frac{\partial L}{\partial w_{11}}
=\frac{\partial L}{\partial\hat y}
\frac{\partial\hat y}{\partial h_1}
\frac{\partial h_1}{\partial z_1}
\frac{\partial z_1}{\partial w_{11}}.
$$

Each factor answers a small question. How does the weight affect the weighted sum? How does the activation respond? How strongly does the output use that activation? How does the loss respond to the output?

If a value affects the loss through several downstream paths, their contributions add. **Backpropagation** organizes these chain-rule calculations in reverse order, reusing sensitivities rather than recomputing each path from scratch.

## 7. Backpropagate through all 13 parameters

Every value in this section comes from the original forward pass. We will finish calculating the entire gradient before changing any parameters.

### Start with the output error

Differentiating the loss gives

$$
\frac{\partial L}{\partial\hat y}=\hat y-y=-\tfrac12.
$$

The negative sign agrees with our intuition: increasing a prediction that is too low would reduce its error.

Since $$\hat y=v_1h_1+v_2h_2+c$$,

$$
\frac{\partial\hat y}{\partial v_1}=h_1,\qquad
\frac{\partial\hat y}{\partial v_2}=h_2,\qquad
\frac{\partial\hat y}{\partial c}=1.
$$

Therefore,

$$
\begin{aligned}
\frac{\partial L}{\partial v_1}&=(\hat y-y)h_1=(-\tfrac12)(1)=-\tfrac12,\\
\frac{\partial L}{\partial v_2}&=(\hat y-y)h_2=(-\tfrac12)(0)=0,\\
\frac{\partial L}{\partial c}&=\hat y-y=-\tfrac12.
\end{aligned}
$$

The second output weight receives zero gradient because it multiplies a zero activation.

### Pass through the activation

Away from zero, ReLU has the derivative

$$
\operatorname{ReLU}'(z)=
\begin{cases}0,&z<0,\\1,&z>0.\end{cases}
$$

On its positive branch it is the identity function; on its negative branch it is constant. At zero, the left and right slopes disagree, so the ordinary derivative does not exist. Our implementation chooses zero at that corner. The worked image has pre-activations 1 and −1, so its gradient does not depend on that convention. The vertical images do encounter the corner at initialization.

Write the sensitivity to each hidden pre-activation as

$$
\delta_j=\frac{\partial L}{\partial z_j}.
$$

The chain rule gives

$$
\delta_j=(\hat y-y)v_j\operatorname{ReLU}'(z_j).
$$

For our image,

$$
\delta_1=(-\tfrac12)(\tfrac12)(1)=-\tfrac14,
\qquad
\delta_2=(-\tfrac12)(\tfrac12)(0)=0.
$$

The first feature can increase to help the prediction. Small changes to the second feature's incoming parameters leave its pre-activation negative, so ReLU blocks their influence on this example.

### Reach the pixel weights and hidden biases

From $$z_j=\sum_{i=1}^{4}w_{ji}x_i+b_j$$, the local derivatives are

$$
\frac{\partial z_j}{\partial w_{ji}}=x_i,
\qquad
\frac{\partial z_j}{\partial b_j}=1.
$$

Consequently,

$$
\boxed{\frac{\partial L}{\partial w_{ji}}=\delta_jx_i},
\qquad
\boxed{\frac{\partial L}{\partial b_j}=\delta_j}.
$$

The first hidden neuron receives $$\delta_1=-1/4$$. Multiply it by the four pixels:

$$
\begin{aligned}
\frac{\partial L}{\partial w_{11}}&=(-\tfrac14)(1)=-\tfrac14, &
\frac{\partial L}{\partial w_{12}}&=(-\tfrac14)(1)=-\tfrac14,\\
\frac{\partial L}{\partial w_{13}}&=(-\tfrac14)(0)=0, &
\frac{\partial L}{\partial w_{14}}&=(-\tfrac14)(0)=0,\\
\frac{\partial L}{\partial b_1}&=-\tfrac14.
\end{aligned}
$$

For neuron 2, $$\delta_2=0$$, so

$$
\frac{\partial L}{\partial w_{21}}
=\frac{\partial L}{\partial w_{22}}
=\frac{\partial L}{\partial w_{23}}
=\frac{\partial L}{\partial w_{24}}
=\frac{\partial L}{\partial b_2}=0.
$$

We have now differentiated all 13 parameters. Notice the two different reasons for a zero incoming-weight gradient: a **zero source pixel** for $$w_{13},w_{14}$$, or a **zero activation slope** for every weight entering neuron 2.

> **The reusable rule:** a weight's gradient is the sensitivity at its destination multiplied by the activation at its source. For a bias, the source is effectively a constant 1.
{: .prompt-tip }

An inactive neuron is not necessarily useless. The bottom horizontal image activates neuron 2 instead; one example does not tell us what a neuron does across the dataset.

## 8. Take one gradient-descent step

Gradient descent subtracts a scaled gradient:

$$
\theta_{\mathrm{new}}
=\theta_{\mathrm{old}}-\eta\frac{\partial L}{\partial\theta}.
$$

Choose the learning rate $$\eta=1/4$$. For example,

$$
w_{11}^{\mathrm{new}}
=\tfrac12-\tfrac14(-\tfrac14)=\tfrac9{16},
\qquad
v_1^{\mathrm{new}}
=\tfrac12-\tfrac14(-\tfrac12)=\tfrac58.
$$

Here is the complete update:

| Parameter | Original | Gradient | Updated |
|---|---:|---:|---:|
| $$w_{11}$$ | $$1/2$$ | $$-1/4$$ | $$9/16$$ |
| $$w_{12}$$ | $$1/2$$ | $$-1/4$$ | $$9/16$$ |
| $$w_{13}$$ | $$-1/2$$ | 0 | $$-1/2$$ |
| $$w_{14}$$ | $$-1/2$$ | 0 | $$-1/2$$ |
| $$w_{21}$$ | $$-1/2$$ | 0 | $$-1/2$$ |
| $$w_{22}$$ | $$-1/2$$ | 0 | $$-1/2$$ |
| $$w_{23}$$ | $$1/2$$ | 0 | $$1/2$$ |
| $$w_{24}$$ | $$1/2$$ | 0 | $$1/2$$ |
| $$b_1$$ | 0 | $$-1/4$$ | $$1/16$$ |
| $$b_2$$ | 0 | 0 | 0 |
| $$v_1$$ | $$1/2$$ | $$-1/2$$ | $$5/8$$ |
| $$v_2$$ | $$1/2$$ | 0 | $$1/2$$ |
| $$c$$ | 0 | $$-1/2$$ | $$1/8$$ |

Both top-row weights increase. Increasing either one makes the active hidden feature larger for this image. Its bias and outgoing weight increase as well, and the output bias raises the score directly.

> **Do not update in the middle of the backward pass.** The hidden sensitivity used the old $$v_1=1/2$$, not the new $$5/8$$. Calculate all gradients from one parameter snapshot, then update the parameters together.
{: .prompt-warning }

A derivative describes a local approximation, not a guarantee for any finite step. A large learning rate can overshoot or cross activation boundaries. We must run another forward pass to see what actually happened.

## 9. Check the prediction—and the other images

For the same top horizontal image, the updated first pre-activation is

$$
z_1^{\mathrm{new}}
=(\tfrac9{16})(1)+(\tfrac9{16})(1)
+(-\tfrac12)(0)+(-\tfrac12)(0)+\tfrac1{16}
=\tfrac{19}{16}.
$$

It is positive, so $$h_1^{\mathrm{new}}=19/16$$. The second neuron is unchanged and still inactive. The new score is

$$
\hat y_{\mathrm{new}}
=\tfrac58\cdot\tfrac{19}{16}+\tfrac12\cdot0+\tfrac18
=\tfrac{95}{128}+\tfrac{16}{128}
=\boxed{\tfrac{111}{128}}.
$$

The residual is $$-17/128$$, giving

$$
L_{\mathrm{new}}
=\frac12\left(-\frac{17}{128}\right)^2
=\frac{289}{32768}.
$$

That is smaller than the original $$1/8$$. We have observed improvement on the example that supplied the gradient.

### Parameters are shared across images

The update changes a function, not a stored answer for one image. Evaluate all four examples:

| Image | Pixels, row-major | Target | Original score | Updated score |
|---|---|---:|---:|---:|
| Top horizontal | $$(1,1,0,0)$$ | 1 | $$1/2$$ | $$111/128$$ |
| Bottom horizontal | $$(0,0,1,1)$$ | 1 | $$1/2$$ | $$5/8$$ |
| Left vertical | $$(1,0,1,0)$$ | 0 | 0 | $$13/64$$ |
| Right vertical | $$(0,1,0,1)$$ | 0 | 0 | $$13/64$$ |

Both horizontal scores move toward their target. Both vertical scores move away from theirs. For the left vertical image, for instance,

$$
z_1=\tfrac9{16}-\tfrac12+\tfrac1{16}=\tfrac18,
\qquad z_2=-\tfrac12+\tfrac12=0,
$$

so

$$
\hat y=\tfrac58\cdot\tfrac18+\tfrac18=\tfrac{13}{64}.
$$

The original row-comparison feature did not activate for vertical lines. After training on the top line, the changed weights and bias make it activate slightly. This illustrates why checking only the training example can hide side effects.

Nevertheless, the **mean loss over the four images** decreases:

$$
J_{\mathrm{old}}=\frac1{16},
\qquad
J_{\mathrm{new}}
=\frac14\left(\frac{289}{32768}+\frac9{128}
+\frac{169}{8192}+\frac{169}{8192}\right)
=\frac{3945}{131072}.
$$

Using our rule “horizontal if $$\hat y>1/2$$,” the updated network also classifies all four supplied images correctly. That does **not** mean its numerical predictions equal their targets, and it does not establish performance on unseen images. Classification, loss, and generalization answer different questions.

## 10. Repeating the calculation becomes training

For $$N$$ labeled examples, define the average loss

$$
J(\theta)=\frac1N\sum_{n=1}^{N}
L\bigl(f_\theta(x^{(n)}),y^{(n)}\bigr).
$$

Here $$\theta$$ means the collection of parameters, $$f_\theta$$ is the network they define, and the superscript $$n$$ indexes examples rather than powers.

Because differentiation is linear,

$$
\nabla_\theta J=\frac1N\sum_{n=1}^{N}\nabla_\theta L_n.
$$

**Full-batch gradient descent** computes all example gradients at the same parameters, averages them, and then takes one update. **Stochastic gradient descent** uses a sampled example per update. A **mini-batch** uses a small group. Our worked calculation was a single-example update.

For a concrete difference, return to the original parameters. The gradients of the output bias across the top, bottom, left, and right images are

$$
-\tfrac12,\quad-\tfrac12,\quad0,\quad0.
$$

Their average is $$-1/4$$. With learning rate $$1/4$$, a full-batch step changes $$c$$ from 0 to $$1/16$$, rather than the $$1/8$$ from our single-example step. Averaging gradients is not equivalent to updating inside the loop over images: an in-loop update changes the parameters used for subsequent gradients.

### A paper training procedure

1. Record the current parameters and choose an example or batch.
2. Save the forward values and calculate the loss.
3. Work backward using those saved values and unchanged parameters.
4. Average gradients if using a batch.
5. Update the parameters together, then evaluate again.

One pass through a training dataset is an **epoch**. Depending on batch size, an epoch may contain several parameter updates.

### What this small example does not settle

Our initial hidden neurons already compare the rows in useful ways. Starting two neurons identically can keep them identical under deterministic gradient updates, preventing them from developing distinct features. Starting a ReLU neuron negative on every training example can also leave it with no incoming gradient. Initialization matters.

The hand-designed representation can solve these four images, and one particular update improves their average loss. Neither fact proves that arbitrary initial weights and learning rates will converge. Nor do four clean patterns teach robustness to noise, larger images, or objects at arbitrary positions.

For a real image task, we would need a defined label policy, a representative dataset, and evaluation on images excluded from training. This miniature problem isolates the arithmetic that such a training system would repeat.

## 11. Try the calculation yourself

### Exercise 1. Let the other neuron respond

Use the **original** parameters with the bottom horizontal image, $$x=(0,0,1,1)$$ and $$y=1$$. Calculate the forward values and all nonzero gradients. Explain why different pixel weights receive the gradient.

<details markdown="1">
<summary>Show the worked answer</summary>

We obtain $$z_1=-1,z_2=1,h_1=0,h_2=1$$, so $$\hat y=1/2$$ and $$L=1/8$$. The error is $$-1/2$$, giving $$\delta_1=0$$ and $$\delta_2=-1/4$$.

The only nonzero gradients are

$$
\frac{\partial L}{\partial w_{23}}
=\frac{\partial L}{\partial w_{24}}
=\frac{\partial L}{\partial b_2}=-\frac14,
\qquad
\frac{\partial L}{\partial v_2}
=\frac{\partial L}{\partial c}=-\frac12.
$$

The second hidden neuron is active, and the two bottom-row pixels are 1. Those two source pixels supply its nonzero incoming-weight gradients.

</details>

### Exercise 2. Check a vertical image after the update

Use the **updated** parameters with the right vertical image, $$x=(0,1,0,1)$$ and $$y=0$$. Find both pre-activations, the prediction, and the loss.

<details markdown="1">
<summary>Show the worked answer</summary>

The pre-activations are $$z_1=9/16-1/2+1/16=1/8$$ and $$z_2=-1/2+1/2=0$$. Hence $$h_1=1/8,h_2=0$$,

$$
\hat y=\frac58\cdot\frac18+\frac18=\frac{13}{64},
\qquad
L=\frac12\left(\frac{13}{64}\right)^2=\frac{169}{8192}.
$$

The score is below $$1/2$$, so the class decision is correct, even though the squared error has increased from zero.

</details>

### Exercise 3. Representing the exact targets

Keep the **original hidden weights and biases**. Choose output parameters that reproduce all four numerical targets. Why is this not evidence of successful training from arbitrary initialization?

<details markdown="1">
<summary>Show the worked answer</summary>

Choose $$v_1=v_2=1,c=0$$. Then $$\hat y=\operatorname{ReLU}(r)+\operatorname{ReLU}(-r)=|r|$$. The row contrasts are 1, −1, 0, 0, so the scores are 1, 1, 0, 0.

We selected the parameters using knowledge of the problem. This establishes representational capacity, not a history of gradient updates finding those parameters.

</details>

### Exercise 4. A prediction outside the task

Feed a diagonal image, $$x=(1,0,0,1)$$, into the exact construction from Exercise 3. What score does it produce? Does this prove the image is vertical?

<details markdown="1">
<summary>Show the worked answer</summary>

Its row contrast is $$r=(1+0-0-1)/2=0$$, so the construction produces score 0. It cannot distinguish this diagonal from the vertical examples using its row-contrast features.

The diagonal has no supplied target in our task. A numerical output is not proof that an undefined class assignment is correct. We would need to define the expanded task and train and evaluate on appropriate examples.

</details>

## Appendix A. Matrices and deeper networks

Matrices package the same scalar operations. Let inputs and activations be column vectors:

$$
x=\begin{bmatrix}x_1\\x_2\\x_3\\x_4\end{bmatrix},
\quad
W=\begin{bmatrix}
w_{11}&w_{12}&w_{13}&w_{14}\\
w_{21}&w_{22}&w_{23}&w_{24}
\end{bmatrix},
\quad b=\begin{bmatrix}b_1\\b_2\end{bmatrix}.
$$

Then

$$
z=Wx+b,\qquad h=\operatorname{ReLU}(z),\qquad
\hat y=v^\top h+c.
$$

ReLU acts on each entry separately. The weight matrix is $$2\times4$$: one row per receiving neuron and one column per source pixel.

The incoming-weight gradient is an **outer product**:

$$
\nabla_WL=\delta x^\top
=\begin{bmatrix}-1/4\\0\end{bmatrix}
\begin{bmatrix}1&1&0&0\end{bmatrix}
=\begin{bmatrix}-1/4&-1/4&0&0\\0&0&0&0\end{bmatrix}.
$$

These are precisely the eight scalar derivatives from Section 7. The remaining gradients are

$$
\nabla_bL=\delta,\qquad
\nabla_vL=(\hat y-y)h,\qquad
\frac{\partial L}{\partial c}=\hat y-y.
$$

For a deeper network, write the input as $$a^{(0)}=x$$ and each layer as

$$
z^{(\ell)}=W^{(\ell)}a^{(\ell-1)}+b^{(\ell)},
\qquad a^{(\ell)}=\phi_\ell(z^{(\ell)}).
$$

For elementwise activations, the backward recurrence is

$$
\delta^{(\ell)}
=\left((W^{(\ell+1)})^\top\delta^{(\ell+1)}\right)
\odot\phi_\ell'(z^{(\ell)}).
$$

The transpose sums the downstream sensitivity paths arriving at each neuron; $$\odot$$ means entry-by-entry multiplication. The parameter gradients remain

$$
\nabla_{W^{(\ell)}}L
=\delta^{(\ell)}(a^{(\ell-1)})^\top,
\qquad \nabla_{b^{(\ell)}}L=\delta^{(\ell)}.
$$

More layers repeat the same local reasoning. A layer with $$n_{\ell-1}$$ inputs and $$n_\ell$$ neurons has $$n_\ell(n_{\ell-1}+1)$$ trainable weights and biases. Our two layers therefore have $$2(4+1)+1(2+1)=13$$ parameters.

## Appendix B. Why not use a probability output?

For binary classification, it is common to apply a sigmoid to the output pre-activation $$s$$:

$$
\hat y=\sigma(s)=\frac1{1+e^{-s}},
\qquad \sigma'(s)=\sigma(s)(1-\sigma(s)).
$$

Finite inputs give outputs strictly between 0 and 1. This permits a model-probability interpretation, although the range alone does not establish calibration.

With our squared-error loss, the output sensitivity would become

$$
\frac{\partial L}{\partial s}
=(\hat y-y)\hat y(1-\hat y).
$$

With **binary cross-entropy** instead,

$$
L_{\mathrm{BCE}}=-y\log\hat y-(1-y)\log(1-\hat y),
$$

the sigmoid and loss derivatives combine to give

$$
\frac{\partial L_{\mathrm{BCE}}}{\partial s}=\hat y-y.
$$

The chain-rule procedure is unchanged, but its output factor depends on **both the activation and the loss**. We used an identity output and squared error so that the whole learning step could be calculated with exact fractions, without exponentials or logarithms.

## Appendix C. Check your paper work with Python

The [complete Python implementation]({{ '/assets/code/neural_network.py' | relative_url }}) uses the standard library's `Fraction` type. It implements the forward pass, loss, all 13 gradients, single-example updates, and full-batch updates without a neural-network library or automatic differentiation.

Save it as `neural_network.py`, then run:

```sh
python3 neural_network.py
```

It prints the four images' before/after scores and the exact mean loss. To reproduce just the worked example, run the following from the same directory as the downloaded file:

```python
from fractions import Fraction as F
from neural_network import INITIAL, forward, loss, step

image = (1, 1, 0, 0)
updated = step(INITIAL, image, 1, rate=F(1, 4))

print(forward(INITIAL, image)[-1])  # 1/2
print(forward(updated, image)[-1])  # 111/128
print(loss(updated, image, 1))     # 289/32768
```

A useful independent hand check is to vary only $$v_1$$ at the original parameters. The worked image has $$h_1=1,h_2=0,c=0$$, so

$$
L(v_1)=\frac12(v_1-1)^2.
$$

For any nonzero rational $$\varepsilon$$, the centered difference is

$$
\frac{L(v_1+\varepsilon)-L(v_1-\varepsilon)}{2\varepsilon}
=v_1-1.
$$

At $$v_1=1/2$$, this is exactly $$-1/2$$, matching backpropagation. Exactness here comes from the quadratic; finite differences generally approximate derivatives, and a check that crosses a ReLU corner requires extra care.

The project also includes independent symbolic checks and the source/data for all three figures. Repeated batch updates are a further experiment you can run with a chosen initialization and learning rate—not a convergence claim made by the single worked step.

## Appendix D. Notation at a glance

| Symbol | Meaning |
|---|---|
| $$x_i$$ | Pixel value at fixed row-major position $$i$$ |
| $$y,\hat y$$ | Supplied target and predicted score |
| $$w_{ji}$$ | Weight from pixel $$i$$ to hidden neuron $$j$$ |
| $$b_j$$ | Hidden-neuron bias |
| $$z_j,h_j$$ | Hidden pre-activation and activation |
| $$v_j,c$$ | Output weight and output bias |
| $$r,q$$ | Row-ink and column-ink contrasts used to explain the representation |
| $$L,J$$ | One-example loss and mean dataset loss |
| $$\theta,\eta$$ | Parameter collection and learning rate |
| $$\delta_j$$ | Loss sensitivity to hidden pre-activation $$z_j$$ |

## References and further study

- Stanford CS231n, [*Backpropagation, Intuitions*](https://cs231n.github.io/optimization-2/), for local derivatives and computational graphs.
- Stanford CS231n, [*Neural Networks, Part 1*](https://cs231n.github.io/neural-networks-1/), for neurons, activations, and network architectures.
- Ji-Ha Kim, [*Introduction to Stochastic Calculus*](https://jiha-kim.github.io/posts/introduction-to-stochastic-calculus/), as an example of motivation-first mathematical exposition with derivations, figures, and optional appendices.

The four-image dataset, worked arithmetic, prose, and figures are constructed for this tutorial. The article takes structural inspiration from [Ji-Ha Kim's mathematical blog](https://jiha-kim.github.io/) and uses the [Chirpy Jekyll theme](https://github.com/cotes2020/jekyll-theme-chirpy). No prose or figures from the reference blog are reproduced.
