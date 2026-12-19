# Batch Gradient Descent is an algorithm that calculates all losses with typically 0 starting weights -> takes cost -> tries to reduce it.

# This function calculates all losses of each instance using "Mean Squared Errors" technique.
# Then calculates the cost function which is sum of all losses divided to instance count.
def compute_cost(
    features: list[float], labels: list[float], bias: float, weight: float
) -> float:
    total_loss = 0.0
    for x_val, y_val in zip(features, labels):
        pred = bias + weight * x_val    # THE MAIN FORMULA OF SINGLE PARAMETER LINEAR REGRESSION. CURRENTLY THERE IS NO BIAS, WEIGHT OR X_VAL.
                                        # THOSE VALUES WILL BE CALCULATED AND TAKEN FROM THE gradient_descent_step() FUNCTION.

        loss = (pred - y_val) ** 2      # EACH INSTANCE LOSS CALCULATED WITH MSE.
        total_loss += loss              # TOTAL LOSS IS SUM OF ALL INDIVIDUAL INSTANCE LOSSES.
    return total_loss / len(labels)     # RETURNS COST VALUE. BIGGER THE COST, BIGGER THE FAILURE. WE WILL TRY TO REDUCE THIS VALUE.


def gradient_descent_step(
    features: list[float],
    labels: list[float],
    bias: float,
    weight: float,
    learning_rate: float,
) -> tuple[float, float]:
    grad_bias = 0.0
    grad_weight = 0.0
    n = len(features)

    # MSE = (1/n) * sum((pred - y)**2) differentiations are:
    # d(MSE)/d(bias)   = (2/n) * sum(pred - y)
    # d(MSE)/d(weight) = (2/n) * sum((pred - y) * x)
    for x_val, y_val in zip(features, labels):
        pred = bias + weight * x_val    # THIS IS THE SINGLE PARAMETER LINEAR REGRESSION FUNCTION, THIS IS WHERE THE PREDICTION PART COMES IN.
        error = pred - y_val
        grad_bias += error
        grad_weight += error * x_val

    grad_bias = (2.0 / n) * grad_bias
    grad_weight = (2.0 / n) * grad_weight

    new_bias = bias - learning_rate * grad_bias
    new_weight = weight - learning_rate * grad_weight
    return new_bias, new_weight


# TRAINING CYCLE
x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]            # HOW MANY HOURS A STUDENT AT INDEX "i" HAD STUDIED.
y = [50.0, 55.0, 65.0, 70.0, 75.0, 80.0, 85.0, 90.0, 95.0]   # WHAT GRADE DID THE STUDENT AT INDEX "i" GOT.

bias = 0.0
weight = 0.0
learning_rate = 0.01
epochs = 1000          # ITERATE 1000 TIMES.

for epoch in range(epochs):
    bias, weight = gradient_descent_step(x, y, bias, weight, learning_rate)
    if epoch % 200 == 0 or epoch == epochs - 1:
        cost = compute_cost(x, y, bias, weight)
        print(
            f"Epoch {epoch:4d} | Cost: {cost:8.4f} | bias: {bias:7.4f} | weight: {weight:7.4f}"
        )
