import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

df = pd.read_csv('train.csv')
print("数据前5行：")
print(df.head())
print(f"数据形状：{df.shape}")

x_data = df['x'].values
y_data = df['y'].values

def compute_loss(w, b, x, y):
    y_pred = w * x + b
    loss = np.mean((y_pred - y) ** 2)
    return loss

def gradient_descent(x, y, learning_rate=0.0001, epochs=1000):
    w = 0.0
    b = 0.0
    n = len(x)
    w_history = []
    b_history = []
    loss_history = []

    for epoch in range(epochs):
        y_pred = w * x + b
        loss = np.mean((y_pred - y) ** 2)
        dw = (2 / n) * np.sum((y_pred - y) * x)
        db = (2 / n) * np.sum(y_pred - y)
        w = w - learning_rate * dw
        b = b - learning_rate * db

        if epoch % 10 == 0:  # 每10个epoch记录一次
            w_history.append(w)
            b_history.append(b)
            loss_history.append(loss)

    return w, b, w_history, b_history, loss_history
w_final, b_final, w_history, b_history, loss_history = gradient_descent(x_data, y_data)
print(f"最终参数：w = {w_final:.4f}, b = {b_final:.4f}")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
ax1.plot(w_history, loss_history, 'b-', linewidth=2)
ax1.set_xlabel('w')
ax1.set_ylabel('Loss')
ax1.set_title('w和Loss之间的关系')
ax1.grid(True)
ax2.plot(b_history, loss_history, 'r-', linewidth=2)
ax2.set_xlabel('b')
ax2.set_ylabel('Loss')
ax2.set_title('b和Loss之间的关系')
ax2.grid(True)
plt.tight_layout()
plt.savefig('loss_vs_parameters.png')
plt.show()
fig = plt.figure(figsize=(12, 8))
ax = fig.add_subplot(111, projection='3d')
sample_indices = np.linspace(0, len(w_history) - 1, 50, dtype=int)
w_sample = [w_history[i] for i in sample_indices]
b_sample = [b_history[i] for i in sample_indices]
loss_sample = [loss_history[i] for i in sample_indices]
scatter = ax.scatter(w_sample, b_sample, loss_sample, c=loss_sample, cmap='viridis', s=50)
ax.set_xlabel('w')
ax.set_ylabel('b')
ax.set_zlabel('Loss')
ax.set_title('w, b和Loss的3D关系图')
plt.colorbar(scatter)
plt.savefig('3d_loss_relationship.png')
plt.show()
plt.figure(figsize=(10, 6))
plt.scatter(x_data, y_data, alpha=0.5, label='实际数据')
x_range = np.linspace(min(x_data), max(x_data), 100)
y_pred = w_final * x_range + b_final
plt.plot(x_range, y_pred, 'r-', linewidth=2, label=f'拟合直线: y = {w_final:.4f}x + {b_final:.4f}')
plt.xlabel('x')
plt.ylabel('y')
plt.title('线性回归拟合结果')
plt.legend()
plt.grid(True)
plt.savefig('regression_fit.png')
plt.show()
print("\nGit提交说明：")
print("1. 初始化Git仓库: git init")
print("2. 添加文件: git add .")
print("3. 提交更改: git commit -m '完成线性回归模型训练和可视化'")
print("4. 连接到远程仓库: git remote add origin [仓库URL]")
print("5. 推送到远程仓库: git push -u origin main")