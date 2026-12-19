## Slide 3 — Neural Networks

We started the independent study by looking at how a neural network is constructed by hand and how the training process works.

## Slide 4 — What does a neuron do?

A neuron receives numerical inputs, represented here by x₁ and x₂. We multiply each input by its corresponding weight and add a bias to obtain our pre-activation value, z.

We then apply a nonlinear activation function to obtain our output, h.

The weights and bias are trainable parameters, whereas the inputs are not.

We've assumed the values listed on the slide, so our pre-activation simply calculates the difference between the inputs.

I've chosen the Rectified Linear Unit, or ReLU, which maps z to zero if it's nonpositive and preserves z if it's positive.

With our chosen inputs, both our pre-activation and output equal 1.

## Slide 5 — From one neuron to a network: The forward pass

We now introduce a second hidden neuron that receives the same inputs but uses different weights.

A weight of 1 preserves an input's contribution, while −1 reverses its sign. Our first neuron therefore detects how much x₁ exceeds x₂, while our second detects the opposite.

This is an example of feature extraction. Although we've manually constructed these features, trained networks learn useful features through optimization.

We express the network using vectors and matrices because, in practice, neural networks contain enormous numbers of parameters.

We combine the hidden activations, assuming output weights of one-half each and an output bias of zero, to obtain our final prediction, ŷ, of one-half.

This completes a forward pass: propagating inputs through the network until a prediction is produced.

Our six weights and three biases give us nine trainable parameters, making training a nine-dimensional optimization problem.

## Slide 6 — Why the hidden layer matters: XOR

XOR is an example of a function that is not linearly separable. It returns 1 when two binary inputs differ and 0 when they're the same.

Each point represents a possible input combination. Because the classes occupy opposite corners, no single straight line can place all the zeros on one side and all the ones on the other.

Mathematically, if we try to represent XOR using an affine function, matching the first three inputs requires both weights to equal 1 and the bias to equal zero.

However, substituting (1,1) produces 2 rather than the required output of zero, creating a contradiction.

Our nonlinear hidden layer overcomes this limitation by transforming the original inputs. As the table shows, we can then simply add the hidden activations to compute XOR exactly.

We've demonstrated that a network can represent XOR by manually selecting parameters. Now we want to understand how it can learn those parameters independently.

## Slide 7 — Forward pass and loss

Returning to our original output weights of one-half, we introduce a training example with inputs of 1 and 0 and a target, or response variable, of 1.

Our forward pass produces a prediction of one-half.

To measure the prediction error, we construct a loss function by squaring the difference between the prediction and target, including a factor of one-half to simplify differentiation.

Our initial loss is one-eighth.

Differentiating with respect to the prediction gives us the prediction minus the target.

Using a first-order Taylor approximation, this derivative tells us how sensitive the loss is to small changes in the prediction.

Since it's negative, increasing our prediction slightly would decrease the loss. However, the prediction itself is not trainable, so we need to determine how changing the weights and biases affects the loss.

## Slide 8 — Backpropagation

This is where backpropagation comes in.

During forward propagation, we calculate values from the inputs through to the loss. During backpropagation, we move in the opposite direction, applying the chain rule to calculate how each parameter affects the loss.

For example, to calculate the first neuron's pre-activation gradient, we multiply the loss derivative, the corresponding output weight, and the derivative of ReLU.

Our first neuron has a positive pre-activation, so it's active and its ReLU derivative equals 1. This gives us a gradient of negative one-quarter.

Our second neuron has a negative pre-activation, so its output is zero and small changes to its pre-activation have no effect. Its ReLU derivative is therefore zero, blocking the gradient.

Continuing this process gives us gradients for all nine parameters.

Importantly, backpropagation calculates gradients but does not update the parameters.

## Slide 9 — Gradient descent

To update our parameters, we use gradient descent.

The gradient points in the direction of steepest local increase in the loss, so we move in the opposite direction.

We subtract each parameter's gradient multiplied by a learning rate, which we've chosen to be one-quarter.

For example, our first hidden weight has a negative gradient, so it increases from 1 to seventeen-sixteenths.

We calculate all gradients using the original parameters before updating them simultaneously.

## Slide 10 — Did the network learn?

We now perform another forward pass using the updated parameters and the same training example.

As you can see, our prediction moves closer to the target of 1, and our loss decreases by approximately 88 percent.

We've successfully demonstrated one training step entirely by hand. To learn XOR completely, we would repeat this process across the entire training dataset.

## Transformers & Architecture — speaker script

Target: 3 minutes 45 seconds. Speak conversationally; point to equations and diagrams instead of reading all notation aloud.

### 1. Transformers & Architecture — 25 seconds (Slides 11–12)

We can now move from the small neural network we constructed by hand to the architecture used in language models. First, text is divided into tokens, and each token is assigned a numerical ID. An embedding matrix maps that ID to a learned vector. Stacking these vectors gives us an input matrix, which passes through repeated transformer blocks and eventually produces probabilities for the next token.

### 2. Self-attention — 45 seconds (Slide 13)

Self-attention allows tokens to incorporate information from other tokens. We create three learned projections of the input: queries, keys, and values. A query describes what information a token is looking for; keys describe what it can match against; and values contain the information it retrieves.

We calculate scaled dot products between queries and keys, mask future tokens, and apply softmax to obtain weights. Multiplying these weights by the values gives a contextual representation. For example, when continuing this sentence, information about the boy eating and the color blue is useful. Multiple attention heads learn different projections in parallel, and we combine their outputs.

### 3. RoPE — 25 seconds (Slide 14)

Attention also needs information about word order. Rotary position embeddings rotate pairs of query and key coordinates by angles determined by their positions. These rotations preserve vector length, but their dot products now depend on relative position. Different rotation frequencies allow attention to encode relationships at different distances.

### 4. Transformer block and MoE — 40 seconds (Slide 15)

A transformer repeatedly alternates attention with a feed-forward neural network, or MLP. Attention mixes information across tokens, while the MLP independently transforms each token's representation using learned weights and a nonlinear activation, much like our earlier network. Normalization regulates the scale of activations, and residual connections help preserve information and gradients.

Mixture of Experts replaces some dense MLPs with multiple expert networks. A learned router selects a small subset for each token, increasing total parameter capacity without requiring every expert to run.

### 5. Autoregressive decoding and the KV cache — 40 seconds (Slide 16)

Language models generate autoregressively: they predict a next token, append it, and repeat. Causal attention prevents a token from looking ahead. Since adding a token cannot change earlier causal representations, we can store their keys and values rather than recomputing them during each forward pass. We only calculate the new token's projections and attend to the cached keys and values. This trades memory for computation, and the cache grows with the length of the sequence.

### 6. GQA and latent attention — 40 seconds (Slide 17)

Standard multi-head attention stores separate keys and values for each head. Grouped-query attention lets several query heads share one key-value pair. For example, going from 64 to eight KV heads reduces that cache by a factor of eight.

Multi-head latent attention goes further, learning a compact shared representation from which keys and values can be derived. DeepSeek also retains a small positional key. Both techniques reduce cache storage; MoE instead reduces active feed-forward computation. These architectural choices directly affect the cost of inference.

---

## Source and technical notes (not part of the timed script)

- Michel Fabrice Serret, *Understanding Transformers and Attention Mechanisms: An Introduction for Applied Mathematicians* (2026), sections 1–4: https://arxiv.org/pdf/2604.00965. Embeddings, matrix formulation, attention heads, decoder architecture, KV caching, GQA and MLA.
- arb8020, *llm architecture - notes*: https://arb8020.github.io/research-notes/llm-architecture-discovery-fiction/. Intuition behind attention, MLPs, residuals, RoPE and caching. Sentence example adapted; weights and toy embedding numbers are illustrative, not measured model activations.
- DeepSeek-AI, *DeepSeek-V2* (2024), section 2: https://arxiv.org/abs/2405.04434. Supplemental primary source for sparse expert routing and decoupled RoPE in MLA.

Clarifications: a dot product equals cosine similarity only when both vectors have unit norm; scaled dot-product attention also divides by the square root of the head dimension; for rows representing queries and columns representing keys, the causal mask blocks entries above the diagonal. The attention output is a hidden representation, not vocabulary logits; the final output projection produces those logits. The displayed MLA equations are the compressed content path, not the complete position-aware architecture. Cache ratios assume equal token counts, head dimensions, layers, and precision. The MLP equation illustrates a conventional feed-forward network in column-vector notation; many modern models use a gated variant (e.g., SwiGLU).
