import pygame
import numpy as np
import matplotlib.pyplot as plt

pygame.init()

screen = pygame.display.set_mode((600, 400))
screen.fill((255, 255, 255))

drawing = False
last_pos = None

points = []
N = 5
m = len(points)
xlist = []
ylist = []

def multiplymatrices(A, B):
    return np.dot(A, B)
    # Use NumPy's fast, well-tested dot product instead of the manual triple-loop.
    # The original manual implementation is left commented below for reference.
    # result = np.zeros((len(A), len(B[0])))
    # for i in range(len(A)):
    #     for j in range(len(B[0])):
    #         for k in range(len(A[0])):
    #             result[i][j] += A[i][k] * B[k][j]

    
def buildMatrix(x, T, N):
    designmatrix = np.array(np.zeros((1, 1 + 2*N)))
    designmatrix[0][0] = 1
    for i in range(1, N + 1):
        designmatrix[0][2 * i - 1] = np.cos(i * x * 2 * np.pi / T)
        designmatrix[0][2 * i] = np.sin(i * x * 2 * np.pi / T)
    return designmatrix

def yfunc(T, N, points, x):
    dmatrix = np.array(buildMatrix(points[0][0], T, N))
    ymatrix = np.array([[points[0][1]]])
    for i in range(1, len(points)):
        dmatrix = np.vstack([dmatrix, buildMatrix(points[i][0], T, N)])
        ymatrix = np.vstack([ymatrix, [points[i][1]]])
    inversed = np.linalg.inv(multiplymatrices(transpose(dmatrix), dmatrix))
    beta = multiplymatrices(multiplymatrices(inversed, transpose(dmatrix)), ymatrix)
    return multiplymatrices(buildMatrix(x, T, N), beta)[0][0]

def fit_series(points, T, N):
    dmatrix = np.array(buildMatrix(points[0][0], T, N))
    ymatrix = np.array([[points[0][1]]])
    for i in range(1, len(points)):
        dmatrix = np.vstack([dmatrix, buildMatrix(points[i][0], T, N)])
        ymatrix = np.vstack([ymatrix, [points[i][1]]])
    inversed = np.linalg.inv(multiplymatrices(transpose(dmatrix), dmatrix))
    beta = multiplymatrices(multiplymatrices(inversed, transpose(dmatrix)), ymatrix)
    return beta

def series_equation(beta, N, T):
    parts = [f"{beta[0][0]:.3f}"]
    for i in range(1, N + 1):
        a = beta[2 * i - 1][0]
        c = beta[2 * i][0]
        parts.append(f"{a:.3f} cos(2pi*{i}x/{T:.3f})")
        parts.append(f"{c:.3f} sin(2pi*{i}x/{T:.3f})")
    return "y = " + " + ".join(parts)

def RSME(n, y, yhat):
    sum = 0
    for point in range(len(y)):
        sum += (y[point] - yhat[point]) ** 2
    return np.sqrt(sum / n)

def RSquared(n, y, yhat):
    uppersum = 0
    lowersum = 0
    for point in range(len(y)):
        uppersum += (y[point] - yhat[point]) ** 2
        lowersum += (y[point] - np.mean(y)) ** 2
    return 1 - (uppersum / lowersum)



def transpose(matrix): # make own later
    return np.transpose(matrix)


def model_score(N, rmse, r2):
    return rmse + (1 - r2) + (N * 0.05)


def choose_best_model(models):
    return min(models, key=lambda model: model_score(model["N"], model["rmse"], model["r2"]))


def pygame_to_matplotlib(points, width=600, height=400): # coordinate switching since they are flipped in pygame and matplotlib
    xs = [p[0] for p in points]
    ys = [height - p[1] for p in points]
    return xs, ys


def average_duplicate_x_values(xs, ys):
    totals = {}
    counts = {}
    for x, y in zip(xs, ys):
        totals[x] = totals.get(x, 0) + y
        counts[x] = counts.get(x, 0) + 1

    unique_xs = sorted(totals.keys())
    averaged_ys = [totals[x] / counts[x] for x in unique_xs]
    return unique_xs, averaged_ys



#β = (X^(T) * X)^(−1) * X^T * Y


running = True
while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

        elif event.type == pygame.MOUSEBUTTONDOWN:
            drawing = True
            last_pos = event.pos

        elif event.type == pygame.MOUSEBUTTONUP:
            drawing = False

        elif event.type == pygame.MOUSEMOTION and drawing:
            pygame.draw.line(
                screen,
                (0, 0, 0),
                last_pos,
                event.pos,
                5
            )
            points.append(event.pos)
            last_pos = event.pos
            #print(yfunc((max(xlist)-min(xlist)), 3, points))

        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_e:
                if len(points) == 0:
                    continue
                x_px, y_mpl = pygame_to_matplotlib(points, 600, 400)
                x_px, y_mpl = average_duplicate_x_values(x_px, y_mpl)
                cleaned_points = list(zip(x_px, y_mpl))
                t = np.arange(min(x_px), max(x_px), 0.5)
                T = max(x_px) - min(x_px)
                models = []
                for Ni in range(1, 21):
                    y_pred_px = [yfunc(T, Ni, cleaned_points, x) for x in t]
                    y_pred_mpl = y_pred_px
                    rmse = RSME(len(y_pred_px), y_mpl, y_pred_mpl)
                    r2 = RSquared(len(y_pred_px), y_mpl, y_pred_mpl)
                    beta = fit_series(cleaned_points, T, Ni)
                    models.append({"N": Ni, "rmse": rmse, "r2": r2, "x": t, "y": y_pred_mpl, "beta": beta})
                    print("Ni:", str(Ni), "RSME:", str(rmse))
                    print("Ni:", str(Ni), "RSquared:", str(r2))

                best_model = choose_best_model(models)
                print("Best model N:", best_model["N"])

                plt.figure("All N values")
                plt.scatter(x_px, y_mpl, s=4, label='drawn')
                for model in models:
                    plt.plot(model["x"], model["y"], label=f'N={model["N"]}')
                plt.xlim(0, 600)
                plt.ylim(0, 400)
                plt.legend()

                fig, ax = plt.subplots(num="Single N value")
                view_state = {"index": 0}

                def show_model(index):
                    model = models[index]
                    ax.clear()
                    ax.scatter(x_px, y_mpl, s=4, color='blue', label='drawn')
                    ax.plot(model["x"], model["y"], color='red', label=f'N={model["N"]}')
                    ax.set_xlim(0, 600)
                    ax.set_ylim(0, 400)
                    ax.set_title(f'N={model["N"]}  RMSE={model["rmse"]:.3f}  R2={model["r2"]:.3f}')
                    ax.legend()
                    print("\n" + series_equation(model["beta"], model["N"], T) + "\n")
                    fig.canvas.draw_idle()            
                def on_key(event):
                    if event.key in ("d", " "):
                        view_state["index"] = (view_state["index"] + 1) % len(models)
                        show_model(view_state["index"])
                    elif event.key in ("a"):
                        view_state["index"] = (view_state["index"] - 1) % len(models)
                        show_model(view_state["index"])

                fig.canvas.mpl_connect("key_press_event", on_key)
                show_model(0)
                plt.show()


    pygame.display.flip()

matrix = [[0 for _ in range(N)] for _ in range(m)]

pygame.quit()
