import numpy as np

class LogisticRegression:
    def __init__(self, lr=0.01, epochs=100, lambda_reg=0.0):
        self.lr = lr
        self.epochs = epochs
        self.lambda_reg = lambda_reg
        self.W = None
        self.b = None
        self.train_losses = []
        self.val_losses = []
    
    def softmax(self, z):
        exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)
    
    def cross_entropy_loss(self, y_true, y_pred):
        n_samples = y_true.shape[0]
        y_pred = np.clip(y_pred, 1e-10, 1 - 1e-10)
        loss = -np.sum(y_true * np.log(y_pred)) / n_samples
        if self.lambda_reg > 0:
            loss += self.lambda_reg * np.sum(self.W ** 2)
        return loss
    
    def fit(self, X_train, y_train, X_val, y_val):
        n_samples, n_features = X_train.shape
        n_classes = y_train.shape[1]
        self.W = np.random.randn(n_features, n_classes) * 0.01
        self.b = np.zeros((1, n_classes))
        for epoch in range(self.epochs):
            z = X_train @ self.W + self.b
            y_pred = self.softmax(z)
            train_loss = self.cross_entropy_loss(y_train, y_pred)
            self.train_losses.append(train_loss)
            z_val = X_val @ self.W + self.b
            y_pred_val = self.softmax(z_val)
            val_loss = self.cross_entropy_loss(y_val, y_pred_val)
            self.val_losses.append(val_loss)
            grad = y_pred - y_train
            dW = (X_train.T @ grad) / n_samples + 2 * self.lambda_reg * self.W
            db = np.sum(grad, axis=0, keepdims=True) / n_samples
            self.W -= self.lr * dW
            self.b -= self.lr * db
            if epoch % 10 == 0:
                train_acc = np.mean(np.argmax(y_pred, axis=1) == np.argmax(y_train, axis=1))
                val_acc = np.mean(np.argmax(y_pred_val, axis=1) == np.argmax(y_val, axis=1))
                print(f"Epoch {epoch}: Train Loss = {train_loss:.4f}, Train Acc = {train_acc:.4f}, Val Loss = {val_loss:.4f}, Val Acc = {val_acc:.4f}")
    
    def predict(self, X):
        z = X @ self.W + self.b
        y_pred = self.softmax(z)
        return np.argmax(y_pred, axis=1)
    
    def evaluate(self, X, y):
        y_pred = self.predict(X)
        y_true = np.argmax(y, axis=1)
        accuracy = np.mean(y_pred == y_true)
        return accuracy

class SVM:
    def __init__(self, lr=0.01, lambda_reg=0.01, epochs=100):
        self.lr = lr
        self.lambda_reg = lambda_reg
        self.epochs = epochs
        self.W = None
        self.b = None
        self.train_losses = []
        self.val_losses = []
    
    def hinge_loss(self, X, y, W, b):
        n_samples = X.shape[0]
        scores = X @ W + b
        correct_class_scores = scores[np.arange(n_samples), y]
        margins = scores - correct_class_scores[:, np.newaxis] + 1
        margins[np.arange(n_samples), y] = 0
        margins = np.maximum(0, margins)
        loss = np.sum(margins) / n_samples
        loss += self.lambda_reg * np.sum(W ** 2)
        return loss, margins
    
    def fit(self, X_train, y_train, X_val, y_val):
        n_samples, n_features = X_train.shape
        n_classes = 4
        self.W = np.random.randn(n_features, n_classes) * 0.01
        self.b = np.zeros((1, n_classes))
        y_train_int = np.argmax(y_train, axis=1)
        y_val_int = np.argmax(y_val, axis=1)
        for epoch in range(self.epochs):
            train_loss, margins = self.hinge_loss(X_train, y_train_int, self.W, self.b)
            self.train_losses.append(train_loss)
            val_loss, _ = self.hinge_loss(X_val, y_val_int, self.W, self.b)
            self.val_losses.append(val_loss)
            grad_mask = (margins > 0).astype(float)
            grad_mask[np.arange(X_train.shape[0]), y_train_int] = -np.sum(grad_mask, axis=1)
            dW = (X_train.T @ grad_mask) / n_samples + 2 * self.lambda_reg * self.W
            db = np.sum(grad_mask, axis=0, keepdims=True) / n_samples
            self.W -= self.lr * dW
            self.b -= self.lr * db
            train_acc = self.evaluate(X_train, y_train)
            val_acc = self.evaluate(X_val, y_val)
            if epoch % 10 == 0:
                print(f"Epoch {epoch}: Train Loss = {train_loss:.4f}, Train Acc = {train_acc:.4f}, Val Loss = {val_loss:.4f}, Val Acc = {val_acc:.4f}")
    
    def predict(self, X):
        scores = X @ self.W + self.b
        return np.argmax(scores, axis=1)
    
    def evaluate(self, X, y):
        y_pred = self.predict(X)
        y_true = np.argmax(y, axis=1)
        return np.mean(y_pred == y_true)

class MLP:
    def __init__(self, hidden_size=128, lr=0.01, epochs=100, lambda_reg=0.001):
        self.hidden_size = hidden_size
        self.lr = lr
        self.epochs = epochs
        self.lambda_reg = lambda_reg
        self.W1 = None
        self.b1 = None
        self.W2 = None
        self.b2 = None
        self.train_losses = []
        self.val_losses = []
    
    def relu(self, x):
        return np.maximum(0, x)
    
    def relu_derivative(self, x):
        return (x > 0).astype(float)
    
    def softmax(self, z):
        exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)
    
    def cross_entropy_loss(self, y_true, y_pred):
        n_samples = y_true.shape[0]
        y_pred = np.clip(y_pred, 1e-10, 1 - 1e-10)
        loss = -np.sum(y_true * np.log(y_pred)) / n_samples
        loss += self.lambda_reg * (np.sum(self.W1 ** 2) + np.sum(self.W2 ** 2))
        return loss
    
    def fit(self, X_train, y_train, X_val, y_val):
        n_samples, n_features = X_train.shape
        n_classes = y_train.shape[1]
        self.W1 = np.random.randn(n_features, self.hidden_size) * 0.01
        self.b1 = np.zeros((1, self.hidden_size))
        self.W2 = np.random.randn(self.hidden_size, n_classes) * 0.01
        self.b2 = np.zeros((1, n_classes))
        for epoch in range(self.epochs):
            z1 = X_train @ self.W1 + self.b1
            h1 = self.relu(z1)
            z2 = h1 @ self.W2 + self.b2
            y_pred = self.softmax(z2)
            train_loss = self.cross_entropy_loss(y_train, y_pred)
            self.train_losses.append(train_loss)
            z1_val = X_val @ self.W1 + self.b1
            h1_val = self.relu(z1_val)
            z2_val = h1_val @ self.W2 + self.b2
            y_pred_val = self.softmax(z2_val)
            val_loss = self.cross_entropy_loss(y_val, y_pred_val)
            self.val_losses.append(val_loss)
            grad_z2 = y_pred - y_train
            grad_W2 = (h1.T @ grad_z2) / n_samples + 2 * self.lambda_reg * self.W2
            grad_b2 = np.sum(grad_z2, axis=0, keepdims=True) / n_samples
            grad_h1 = grad_z2 @ self.W2.T
            grad_z1 = grad_h1 * self.relu_derivative(z1)
            grad_W1 = (X_train.T @ grad_z1) / n_samples + 2 * self.lambda_reg * self.W1
            grad_b1 = np.sum(grad_z1, axis=0, keepdims=True) / n_samples
            self.W1 -= self.lr * grad_W1
            self.b1 -= self.lr * grad_b1
            self.W2 -= self.lr * grad_W2
            self.b2 -= self.lr * grad_b2
            train_acc = self.evaluate(X_train, y_train)
            val_acc = self.evaluate(X_val, y_val)
            if epoch % 10 == 0:
                print(f"Epoch {epoch}: Train Loss = {train_loss:.4f}, Train Acc = {train_acc:.4f}, Val Loss = {val_loss:.4f}, Val Acc = {val_acc:.4f}")
    
    def predict(self, X):
        z1 = X @ self.W1 + self.b1
        h1 = self.relu(z1)
        z2 = h1 @ self.W2 + self.b2
        y_pred = self.softmax(z2)
        return np.argmax(y_pred, axis=1)
    
    def evaluate(self, X, y):
        y_pred = self.predict(X)
        y_true = np.argmax(y, axis=1)
        return np.mean(y_pred == y_true)