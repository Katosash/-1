# -*- coding:utf-8 -*-
'''
    @Project   :上课练习 
    @FileName  :机器学习期末作业.py
    @Time      :2025/12/31-8:36
    @Author    :Lenovo
'''
#sklearn实现
# import numpy as np
# import pandas as pd
# import matplotlib.pyplot as plt
# import seaborn as sns
# from sklearn.datasets import load_breast_cancer
# from sklearn.model_selection import train_test_split, cross_val_score
# from sklearn.preprocessing import StandardScaler
# from sklearn.linear_model import LogisticRegression
# from sklearn.neighbors import KNeighborsClassifier
# from sklearn.metrics import (accuracy_score, precision_score, recall_score,
#                              f1_score, roc_auc_score, confusion_matrix, roc_curve,
#                              classification_report)
# import warnings
#
# warnings.filterwarnings('ignore')
#
# # 设置中文字体
# plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']  # 用来正常显示中文标签
# plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号
#
# # 1. 数据加载与探索
# data = load_breast_cancer()
# X = data.data
# y = data.target
# feature_names = data.feature_names
# target_names = ['恶性', '良性']  # 0=恶性, 1=良性
#
# print(f"数据形状: X={X.shape}, y={y.shape}")
# print(f"标签分布: 恶性={np.sum(y == 0)}例, 良性={np.sum(y == 1)}例")
#
# # 2. 数据预处理：标准化
# scaler = StandardScaler()
# X_scaled = scaler.fit_transform(X)
#
# # 3. 划分训练集和测试集 (8:2)
# X_train, X_test, y_train, y_test = train_test_split(
#     X_scaled, y, test_size=0.2, stratify=y, random_state=42
# )
#
# # 4. 模型训练与评估 - 逻辑回归
# print("\n=== 逻辑回归模型 ===")
# lr_model = LogisticRegression(max_iter=1000, random_state=42)
# lr_model.fit(X_train, y_train)
# y_pred_lr = lr_model.predict(X_test)
# y_pred_proba_lr = lr_model.predict_proba(X_test)[:, 1]
#
# print(classification_report(y_test, y_pred_lr, target_names=target_names))
# print(f"逻辑回归 AUC: {roc_auc_score(y_test, y_pred_proba_lr):.4f}")
#
# # 5. 模型训练与评估 - KNN
# print("\n=== K近邻模型 ===")
# knn_model = KNeighborsClassifier(n_neighbors=5)
# knn_model.fit(X_train, y_train)
# y_pred_knn = knn_model.predict(X_test)
# y_pred_proba_knn = knn_model.predict_proba(X_test)[:, 1]
#
# print(classification_report(y_test, y_pred_knn, target_names=target_names))
# print(f"KNN AUC: {roc_auc_score(y_test, y_pred_proba_knn):.4f}")
#
# # 6. 可视化 - 主分析图
# fig, axes = plt.subplots(2, 3, figsize=(16, 12))
# fig.suptitle('乳腺癌诊断模型性能分析', fontsize=16, fontweight='bold')
#
# # 6.1 逻辑回归特征权重（对良性的正向贡献）
# lr_coef = pd.Series(lr_model.coef_[0], index=feature_names).sort_values()
# top_10_for_benign = lr_coef.tail(10)
# top_10_for_benign.plot(kind='barh', ax=axes[0, 0], color='lightgreen')
# axes[0, 0].set_title('逻辑回归：对预测"良性"贡献最大的10个特征')
# axes[0, 0].set_xlabel('权重系数（正值越大，越倾向于良性）')
# axes[0, 0].grid(axis='x', alpha=0.3)
#
# # 6.2 逻辑回归特征权重（对恶性的正向贡献）
# top_10_for_malignant = lr_coef.head(10)
# # 取负值以便于理解（权重负值越大，越倾向于恶性）
# top_10_for_malignant_abs = pd.Series(-top_10_for_malignant.values,
#                                      index=top_10_for_malignant.index).sort_values()
# top_10_for_malignant_abs.plot(kind='barh', ax=axes[0, 1], color='salmon')
# axes[0, 1].set_title('逻辑回归：对预测"恶性"贡献最大的10个特征')
# axes[0, 1].set_xlabel('权重系数绝对值（负值转换，越大越倾向于恶性）')
# axes[0, 1].grid(axis='x', alpha=0.3)
#
# # 6.3 ROC曲线对比
# axes[0, 2].plot([0, 1], [0, 1], 'k--', label='随机猜测', linewidth=1)
#
# # 逻辑回归ROC
# fpr_lr, tpr_lr, _ = roc_curve(y_test, y_pred_proba_lr)
# auc_lr = roc_auc_score(y_test, y_pred_proba_lr)
# axes[0, 2].plot(fpr_lr, tpr_lr, label=f'逻辑回归 (AUC={auc_lr:.3f})',
#                 color='blue', linewidth=2)
#
# # KNN ROC
# fpr_knn, tpr_knn, _ = roc_curve(y_test, y_pred_proba_knn)
# auc_knn = roc_auc_score(y_test, y_pred_proba_knn)
# axes[0, 2].plot(fpr_knn, tpr_knn, label=f'K近邻 (AUC={auc_knn:.3f})',
#                 color='green', linewidth=2)
#
# axes[0, 2].set_xlabel('假阳性率（False Positive Rate）')
# axes[0, 2].set_ylabel('真阳性率（True Positive Rate）')
# axes[0, 2].set_title('ROC曲线对比')
# axes[0, 2].legend(loc='lower right')
# axes[0, 2].grid(True, alpha=0.3)
#
# # 6.4 逻辑回归混淆矩阵
# cm_lr = confusion_matrix(y_test, y_pred_lr)
# sns.heatmap(cm_lr, annot=True, fmt='d', cmap='Blues', ax=axes[1, 0],
#             xticklabels=target_names, yticklabels=target_names,
#             cbar_kws={'label': '样本数'})
# axes[1, 0].set_title(f'逻辑回归混淆矩阵')
# axes[1, 0].set_ylabel('真实标签')
# axes[1, 0].set_xlabel('预测标签')
#
# # 添加详细标注
# axes[1, 0].text(0.5, 1.1, f"准确率: {accuracy_score(y_test, y_pred_lr):.2%}",
#                 transform=axes[1, 0].transAxes, ha='center', fontsize=10)
#
# # 6.5 KNN混淆矩阵
# cm_knn = confusion_matrix(y_test, y_pred_knn)
# sns.heatmap(cm_knn, annot=True, fmt='d', cmap='Greens', ax=axes[1, 1],
#             xticklabels=target_names, yticklabels=target_names,
#             cbar_kws={'label': '样本数'})
# axes[1, 1].set_title(f'K近邻混淆矩阵 (K=5)')
# axes[1, 1].set_ylabel('真实标签')
# axes[1, 1].set_xlabel('预测标签')
# axes[1, 1].text(0.5, 1.1, f"准确率: {accuracy_score(y_test, y_pred_knn):.2%}",
#                 transform=axes[1, 1].transAxes, ha='center', fontsize=10)
#
# # 6.6 指标对比条形图
# metrics = ['准确率', '召回率(恶性)', '精确率(恶性)', 'F1分数(恶性)']
# lr_metrics = [
#     accuracy_score(y_test, y_pred_lr),
#     recall_score(y_test, y_pred_lr, pos_label=0),  # 恶性召回率
#     precision_score(y_test, y_pred_lr, pos_label=0),  # 恶性精确率
#     f1_score(y_test, y_pred_lr, pos_label=0)  # 恶性F1
# ]
# knn_metrics = [
#     accuracy_score(y_test, y_pred_knn),
#     recall_score(y_test, y_pred_knn, pos_label=0),
#     precision_score(y_test, y_pred_knn, pos_label=0),
#     f1_score(y_test, y_pred_knn, pos_label=0)
# ]
#
# x = np.arange(len(metrics))
# width = 0.35
# axes[1, 2].bar(x - width / 2, lr_metrics, width, label='逻辑回归', color='skyblue', alpha=0.8)
# axes[1, 2].bar(x + width / 2, knn_metrics, width, label='K近邻', color='lightgreen', alpha=0.8)
# axes[1, 2].set_xlabel('评估指标')
# axes[1, 2].set_ylabel('分数')
# axes[1, 2].set_title('模型性能指标对比')
# axes[1, 2].set_xticks(x)
# axes[1, 2].set_xticklabels(metrics, rotation=15)
# axes[1, 2].legend()
# axes[1, 2].grid(axis='y', alpha=0.3)
# axes[1, 2].set_ylim(0, 1.05)
#
# # 在条形上添加数值
# for i, v in enumerate(lr_metrics):
#     axes[1, 2].text(i - width / 2, v + 0.02, f'{v:.3f}', ha='center', fontsize=8)
# for i, v in enumerate(knn_metrics):
#     axes[1, 2].text(i + width / 2, v + 0.02, f'{v:.3f}', ha='center', fontsize=8)
#
# plt.tight_layout()
# plt.savefig('乳腺癌诊断模型分析.png', dpi=300, bbox_inches='tight')
# plt.show()
#
# # 7. K值选择分析（单独图表）
# print("\n=== KNN参数K值选择分析 ===")
# k_values = range(1, 31)
# knn_acc_scores = []
# knn_f1_scores = []
#
# for k in k_values:
#     knn_temp = KNeighborsClassifier(n_neighbors=k)
#     # 使用5折交叉验证
#     acc_scores = cross_val_score(knn_temp, X_train, y_train, cv=5, scoring='accuracy')
#     knn_acc_scores.append(acc_scores.mean())
#
#     # 计算恶性类别的F1分数
#     f1_scores = cross_val_score(knn_temp, X_train, y_train, cv=5,
#                                 scoring='f1_macro')  # 使用宏平均F1
#     knn_f1_scores.append(f1_scores.mean())
#
# # 找到最佳K值
# best_k_acc = k_values[np.argmax(knn_acc_scores)]
# best_k_f1 = k_values[np.argmax(knn_f1_scores)]
#
# plt.figure(figsize=(12, 5))
#
# # 准确率曲线
# plt.subplot(1, 2, 1)
# plt.plot(k_values, knn_acc_scores, marker='o', linestyle='-',
#          color='purple', linewidth=2, markersize=6)
# plt.axvline(x=best_k_acc, color='red', linestyle='--', alpha=0.7,
#             label=f'最佳K值(K={best_k_acc})')
# plt.xlabel('邻居数量 (K)')
# plt.ylabel('交叉验证准确率')
# plt.title('KNN: K值对准确率的影响')
# plt.grid(True, alpha=0.3)
# plt.legend()
#
# # 添加最佳点标注
# plt.annotate(f'最佳准确率: {max(knn_acc_scores):.3f}',
#              xy=(best_k_acc, max(knn_acc_scores)),
#              xytext=(best_k_acc + 3, max(knn_acc_scores) - 0.02),
#              arrowprops=dict(arrowstyle='->', color='red'),
#              fontsize=10, color='red')
#
# # F1分数曲线
# plt.subplot(1, 2, 2)
# plt.plot(k_values, knn_f1_scores, marker='s', linestyle='-',
#          color='orange', linewidth=2, markersize=6)
# plt.axvline(x=best_k_f1, color='red', linestyle='--', alpha=0.7,
#             label=f'最佳K值(K={best_k_f1})')
# plt.xlabel('邻居数量 (K)')
# plt.ylabel('交叉验证F1分数（宏平均）')
# plt.title('KNN: K值对F1分数的影响')
# plt.grid(True, alpha=0.3)
# plt.legend()
#
# plt.annotate(f'最佳F1: {max(knn_f1_scores):.3f}',
#              xy=(best_k_f1, max(knn_f1_scores)),
#              xytext=(best_k_f1 + 3, max(knn_f1_scores) - 0.02),
#              arrowprops=dict(arrowstyle='->', color='red'),
#              fontsize=10, color='red')
#
# plt.suptitle('K近邻模型参数选择分析', fontsize=14, fontweight='bold')
# plt.tight_layout()
# plt.savefig('KNN_K值选择分析.png', dpi=300, bbox_inches='tight')
# plt.show()
#
# print(f"基于准确率的最佳K值: {best_k_acc}")
# print(f"基于F1分数的最佳K值: {best_k_f1}")
#
# # 8. 使用最佳K值重新训练KNN模型
# print(f"\n=== 使用最佳K值(K={best_k_acc})重新训练KNN模型 ===")
# best_knn = KNeighborsClassifier(n_neighbors=best_k_acc)
# best_knn.fit(X_train, y_train)
# y_pred_best_knn = best_knn.predict(X_test)
#
# print(f"优化后KNN准确率: {accuracy_score(y_test, y_pred_best_knn):.4f}")
# print(f"优化后KNN F1分数(恶性): {f1_score(y_test, y_pred_best_knn, pos_label=0):.4f}")


#自编代码实现
# breast_cancer_custom_zh.py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix)
from sklearn.datasets import load_breast_cancer
import warnings

warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


# --- 自编逻辑回归 ---
class CustomLogisticRegression:
    def __init__(self, learning_rate=0.01, n_iters=1000):
        self.lr = learning_rate
        self.n_iters = n_iters
        self.weights = None
        self.bias = None
        self.loss_history = []  # 记录损失函数历史

    def _sigmoid(self, z):
        """Sigmoid函数，防止溢出"""
        z = np.clip(z, -500, 500)
        return 1 / (1 + np.exp(-z))

    def fit(self, X, y):
        """使用梯度下降法训练模型"""
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0
        self.loss_history = []

        for iter in range(self.n_iters):
            # 前向传播
            linear_model = np.dot(X, self.weights) + self.bias
            y_predicted = self._sigmoid(linear_model)

            # 计算损失（对数损失）
            epsilon = 1e-15  # 防止log(0)
            y_pred_clipped = np.clip(y_predicted, epsilon, 1 - epsilon)
            loss = -np.mean(y * np.log(y_pred_clipped) + (1 - y) * np.log(1 - y_pred_clipped))
            self.loss_history.append(loss)

            # 计算梯度
            dw = (1 / n_samples) * np.dot(X.T, (y_predicted - y))
            db = (1 / n_samples) * np.sum(y_predicted - y)

            # 更新参数
            self.weights -= self.lr * dw
            self.bias -= self.lr * db

            # 每200次迭代打印一次进度
            if iter % 200 == 0:
                print(f"迭代 {iter}/{self.n_iters}, 损失: {loss:.4f}")

    def predict_proba(self, X):
        """预测概率"""
        linear_model = np.dot(X, self.weights) + self.bias
        return self._sigmoid(linear_model)

    def predict(self, X, threshold=0.5):
        """预测类别"""
        proba = self.predict_proba(X)
        return (proba >= threshold).astype(int)


# --- 自编KNN ---
class CustomKNN:
    def __init__(self, k=5):
        self.k = k
        self.X_train = None
        self.y_train = None

    def fit(self, X, y):
        """KNN训练只是存储数据"""
        self.X_train = X
        self.y_train = y

    def _euclidean_distance(self, x1, x2):
        """计算欧氏距离"""
        return np.sqrt(np.sum((x1 - x2) ** 2))

    def predict(self, X):
        """预测"""
        y_pred = []
        for i, sample in enumerate(X):
            # 计算与所有训练样本的距离
            distances = [self._euclidean_distance(sample, x_train) for x_train in self.X_train]
            # 获取最近的k个邻居的索引
            k_indices = np.argsort(distances)[:self.k]
            # 获取k个邻居的标签
            k_nearest_labels = [self.y_train[i] for i in k_indices]
            # 多数投票
            most_common = Counter(k_nearest_labels).most_common(1)[0][0]
            y_pred.append(most_common)

            # 显示进度
            if i % 20 == 0 and i > 0:
                print(f"  预测进度: {i}/{len(X)} 个样本")

        return np.array(y_pred)

    def predict_proba(self, X):
        """预测概率（返回属于正类的比例）"""
        proba = []
        for i, sample in enumerate(X):
            distances = [self._euclidean_distance(sample, x_train) for x_train in self.X_train]
            k_indices = np.argsort(distances)[:self.k]
            k_nearest_labels = [self.y_train[i] for i in k_indices]
            positive_ratio = np.sum(k_nearest_labels) / self.k
            proba.append(positive_ratio)
        return np.array(proba)


# --- 主程序 ---
print("=== 乳腺癌诊断 - 自编算法实现 ===\n")

# 1. 加载并预处理数据
data = load_breast_cancer()
X = data.data
y = data.target

print(f"数据集信息:")
print(f"  样本数: {X.shape[0]}")
print(f"  特征数: {X.shape[1]}")
print(f"  恶性样本: {np.sum(y == 0)}")
print(f"  良性样本: {np.sum(y == 1)}")

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 划分数据集
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, stratify=y, random_state=42
)

print(f"\n数据划分:")
print(f"  训练集: {X_train.shape[0]} 个样本")
print(f"  测试集: {X_test.shape[0]} 个样本")

# 2. 自编逻辑回归训练与评估
print("\n" + "=" * 50)
print("1. 自编逻辑回归模型训练")
print("=" * 50)

custom_lr = CustomLogisticRegression(learning_rate=0.1, n_iters=2000)
custom_lr.fit(X_train, y_train)

y_pred_custom_lr = custom_lr.predict(X_test)
y_proba_custom_lr = custom_lr.predict_proba(X_test)

# 计算评估指标
acc_lr = accuracy_score(y_test, y_pred_custom_lr)
precision_lr = precision_score(y_test, y_pred_custom_lr, pos_label=0)  # 恶性精确率
recall_lr = recall_score(y_test, y_pred_custom_lr, pos_label=0)  # 恶性召回率
f1_lr = f1_score(y_test, y_pred_custom_lr, pos_label=0)  # 恶性F1
auc_lr = roc_auc_score(y_test, y_proba_custom_lr)

print(f"\n自编逻辑回归测试集性能:")
print(f"  准确率: {acc_lr:.4f}")
print(f"  恶性精确率: {precision_lr:.4f}")
print(f"  恶性召回率: {recall_lr:.4f}")
print(f"  恶性F1分数: {f1_lr:.4f}")
print(f"  AUC: {auc_lr:.4f}")

# 3. 自编KNN训练与评估
print("\n" + "=" * 50)
print("2. 自编K近邻模型训练 (K=5)")
print("=" * 50)

custom_knn = CustomKNN(k=5)
custom_knn.fit(X_train, y_train)

print("开始预测测试集...")
y_pred_custom_knn = custom_knn.predict(X_test)
y_proba_custom_knn = custom_knn.predict_proba(X_test)

# 计算评估指标
acc_knn = accuracy_score(y_test, y_pred_custom_knn)
precision_knn = precision_score(y_test, y_pred_custom_knn, pos_label=0)
recall_knn = recall_score(y_test, y_pred_custom_knn, pos_label=0)
f1_knn = f1_score(y_test, y_pred_custom_knn, pos_label=0)
auc_knn = roc_auc_score(y_test, y_proba_custom_knn)

print(f"\n自编KNN测试集性能:")
print(f"  准确率: {acc_knn:.4f}")
print(f"  恶性精确率: {precision_knn:.4f}")
print(f"  恶性召回率: {recall_knn:.4f}")
print(f"  恶性F1分数: {f1_knn:.4f}")
print(f"  AUC: {auc_knn:.4f}")

# 4. 可视化对比
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
fig.suptitle('自编算法性能分析', fontsize=16, fontweight='bold')

# 4.1 逻辑回归损失曲线
axes[0, 0].plot(custom_lr.loss_history, linewidth=2)
axes[0, 0].set_xlabel('迭代次数')
axes[0, 0].set_ylabel('损失值')
axes[0, 0].set_title('逻辑回归训练损失曲线')
axes[0, 0].grid(True, alpha=0.3)

# 添加最终损失标注
final_loss = custom_lr.loss_history[-1]
axes[0, 0].annotate(f'最终损失: {final_loss:.4f}',
                    xy=(len(custom_lr.loss_history) - 1, final_loss),
                    xytext=(len(custom_lr.loss_history) * 0.7, max(custom_lr.loss_history) * 0.8),
                    arrowprops=dict(arrowstyle='->', color='red'),
                    fontsize=10)

# 4.2 逻辑回归概率分布
axes[0, 1].hist([y_proba_custom_lr[y_test == 0], y_proba_custom_lr[y_test == 1]],
                bins=20, label=['恶性', '良性'], alpha=0.7, color=['red', 'blue'])
axes[0, 1].axvline(x=0.5, color='black', linestyle='--', label='决策阈值(0.5)')
axes[0, 1].set_xlabel('预测概率（属于良性的概率）')
axes[0, 1].set_ylabel('样本数')
axes[0, 1].set_title('逻辑回归预测概率分布')
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)

# 4.3 逻辑回归混淆矩阵
cm_lr_custom = confusion_matrix(y_test, y_pred_custom_lr)
im1 = axes[0, 2].imshow(cm_lr_custom, interpolation='nearest', cmap=plt.cm.Blues)
axes[0, 2].set_title('自编逻辑回归混淆矩阵')
plt.colorbar(im1, ax=axes[0, 2])

# 添加数字标注
for i in range(2):
    for j in range(2):
        axes[0, 2].text(j, i, str(cm_lr_custom[i, j]),
                        ha="center", va="center",
                        color="white" if cm_lr_custom[i, j] > cm_lr_custom.max() / 2 else "black")

axes[0, 2].set_xticks([0, 1])
axes[0, 2].set_yticks([0, 1])
axes[0, 2].set_xticklabels(['预测恶性', '预测良性'])
axes[0, 2].set_yticklabels(['真实恶性', '真实良性'])

# 4.4 KNN概率分布
axes[1, 0].hist([y_proba_custom_knn[y_test == 0], y_proba_custom_knn[y_test == 1]],
                bins=20, label=['恶性', '良性'], alpha=0.7, color=['red', 'blue'])
axes[1, 0].axvline(x=0.5, color='black', linestyle='--', label='决策阈值(0.5)')
axes[1, 0].set_xlabel('预测概率（属于良性的概率）')
axes[1, 0].set_ylabel('样本数')
axes[1, 0].set_title('自编KNN预测概率分布 (K=5)')
axes[1, 0].legend()
axes[1, 0].grid(True, alpha=0.3)

# 4.5 KNN混淆矩阵
cm_knn_custom = confusion_matrix(y_test, y_pred_custom_knn)
im2 = axes[1, 1].imshow(cm_knn_custom, interpolation='nearest', cmap=plt.cm.Greens)
axes[1, 1].set_title('自编KNN混淆矩阵')
plt.colorbar(im2, ax=axes[1, 1])

for i in range(2):
    for j in range(2):
        axes[1, 1].text(j, i, str(cm_knn_custom[i, j]),
                        ha="center", va="center",
                        color="white" if cm_knn_custom[i, j] > cm_knn_custom.max() / 2 else "black")

axes[1, 1].set_xticks([0, 1])
axes[1, 1].set_yticks([0, 1])
axes[1, 1].set_xticklabels(['预测恶性', '预测良性'])
axes[1, 1].set_yticklabels(['真实恶性', '真实良性'])

# 4.6 自编算法指标对比
metrics = ['准确率', '恶性召回率', '恶性精确率', '恶性F1', 'AUC']
lr_scores = [acc_lr, recall_lr, precision_lr, f1_lr, auc_lr]
knn_scores = [acc_knn, recall_knn, precision_knn, f1_knn, auc_knn]

x = np.arange(len(metrics))
width = 0.35
bars1 = axes[1, 2].bar(x - width / 2, lr_scores, width, label='自编逻辑回归', color='skyblue', alpha=0.8)
bars2 = axes[1, 2].bar(x + width / 2, knn_scores, width, label='自编KNN', color='lightgreen', alpha=0.8)

axes[1, 2].set_xlabel('评估指标')
axes[1, 2].set_ylabel('分数')
axes[1, 2].set_title('自编算法性能对比')
axes[1, 2].set_xticks(x)
axes[1, 2].set_xticklabels(metrics, rotation=15)
axes[1, 2].legend()
axes[1, 2].grid(axis='y', alpha=0.3)
axes[1, 2].set_ylim(0, 1.1)

# 在条形上添加数值
for i, (v1, v2) in enumerate(zip(lr_scores, knn_scores)):
    axes[1, 2].text(i - width / 2, v1 + 0.02, f'{v1:.3f}', ha='center', fontsize=8)
    axes[1, 2].text(i + width / 2, v2 + 0.02, f'{v2:.3f}', ha='center', fontsize=8)

plt.tight_layout()
plt.savefig('自编算法性能分析.png', dpi=300, bbox_inches='tight')
plt.show()

# 5. 与sklearn结果对比（需要先运行sklearn版本）
print("\n" + "=" * 50)
print("3. 与sklearn官方库对比")
print("=" * 50)
print("提示: 运行此部分需要先运行sklearn版本获得基准结果")
print("请取消注释下面的代码，并确保已运行sklearn版本")

"""
# 假设已经从sklearn版本获得了以下结果
# y_pred_sklearn_lr, y_pred_sklearn_knn, y_proba_sklearn_lr, y_proba_sklearn_knn

acc_sklearn_lr = accuracy_score(y_test, y_pred_sklearn_lr)
acc_sklearn_knn = accuracy_score(y_test, y_pred_sklearn_knn)

print(f"\n准确率对比:")
print(f"  逻辑回归 - 自编: {acc_lr:.4f}, sklearn: {acc_sklearn_lr:.4f}, 差异: {abs(acc_lr-acc_sklearn_lr):.4f}")
print(f"  KNN - 自编: {acc_knn:.4f}, sklearn: {acc_sklearn_knn:.4f}, 差异: {abs(acc_knn-acc_sklearn_knn):.4f}")

# 可视化对比
plt.figure(figsize=(10, 6))
models = ['逻辑回归', 'K近邻']
x_pos = np.arange(len(models))

plt.bar(x_pos - 0.2, [acc_lr, acc_knn], width=0.4, label='自编实现', color='lightblue', alpha=0.8)
plt.bar(x_pos + 0.2, [acc_sklearn_lr, acc_sklearn_knn], width=0.4, label='sklearn实现', color='lightgreen', alpha=0.8)

plt.xlabel('模型类型')
plt.ylabel('准确率')
plt.title('自编算法与sklearn算法准确率对比')
plt.xticks(x_pos, models)
plt.legend()
plt.grid(axis='y', alpha=0.3)
plt.ylim(0.8, 1.0)

# 添加数值标注
for i, (v1, v2) in enumerate(zip([acc_lr, acc_knn], [acc_sklearn_lr, acc_sklearn_knn])):
    plt.text(i - 0.2, v1 + 0.005, f'{v1:.3f}', ha='center', fontsize=10)
    plt.text(i + 0.2, v2 + 0.005, f'{v2:.3f}', ha='center', fontsize=10)

plt.tight_layout()
plt.savefig('自编与sklearn对比.png', dpi=300, bbox_inches='tight')
plt.show()
"""

print("\n" + "=" * 50)
print("总结:")
print("=" * 50)
