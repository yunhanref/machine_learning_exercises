__name__ = "__GRADIENT_DESCENT__"

def gradient_descent(features:list[float],labels:list[float],learning_rate:float,weight:float,bias:float) -> tuple[float,float]:
    n = len(features)
    bias_gradient = 0.0
    weight_gradient = 0.0
    for x_val,y_val in zip(features,labels):
        prediction = bias + weight * x_val
        plain_error = prediction - y_val
        bias_gradient += plain_error
        weight_gradient += plain_error * x_val
    bias_gradient = (2.0/n) * bias_gradient
    weight_gradient = (2.0/n) * weight_gradient

    new_bias = bias - learning_rate * bias_gradient
    new_weight = weight - learning_rate * weight_gradient
    return new_bias, new_weight

features = [1.0,2.0,3.0,4.0,5.0,6.0,7.0,8.0,9.0]
labels = [10.0,20.0,30.0,40.0,50.0,60.0,70.0,80.0,90.0]
bias = 0.0
weight = 0.0
epoch = 1000
learning_rate = 0.001


if __name__ = "__GRADIENT_DESCENT__":
    for i in range(epoch):
        bias,weight = gradient_descent(features, labels, learning_rate, weight, bias)
    print(f"bias: {bias:.4f}, weight: {weight:.4f}")
    
    instance = 1
    total_plain_error = 0.0
    
    for xi,yi in zip(features,labels):
        plain_error = (bias+weight*xi)-yi
        print(f"Error in instance {instance}: {hata:.2f}")
        step += 1
        total_plain_error += plain_error
    
    print(f"average plain error: {total_plain_error/len(features):.2f}")
