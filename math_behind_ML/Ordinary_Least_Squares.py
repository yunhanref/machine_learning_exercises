calisma_saati = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]
notlar = [50.0, 55.0, 65.0, 70.0, 75.0, 80.0, 85.0, 90.0, 95.0]

def fit_ols(features: list[float], labels: list[float]) -> tuple[float, float]:
    n = len(features)
    if n == 0 or n != len(labels):
        raise ValueError("Girdi listeleri bos olmamali ve esit uzunlukta olmalidir.")

    mean_x = 0.0
    mean_y = 0.0
    cov_xy = 0.0
    var_x = 0.0

    for idx in range(n):
        x_val = float(features[idx])
        y_val = float(labels[idx])
        count = idx + 1

        dx = x_val - mean_x
        mean_x += dx / count

        dy = y_val - mean_y
        mean_y += dy / count

        dx2 = x_val - mean_x
        var_x += dx * dx2
        cov_xy += dx * dy

    if var_x == 0.0:
        raise ValueError("Tum ozellik degerleri ayni; egim hesaplanamaz.")

    weight = cov_xy / var_x
    bias = mean_y - weight * mean_x
    return weight, bias


def make_predictor(weight: float, bias: float):
    def predict(x_input: float) -> float:
        return bias + weight * float(x_input)

    return predict


w, b = fit_ols(calisma_saati, notlar)
predict = make_predictor(w, b)

print(f"weight: {w:.4f}, bias: {b:.4f}")
print(predict(10.0))
