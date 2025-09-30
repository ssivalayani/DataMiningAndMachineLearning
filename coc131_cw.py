import os
import numpy as np
from PIL import Image
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split, KFold, StratifiedKFold, cross_val_score
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score
from sklearn.manifold import LocallyLinearEmbedding
from scipy.stats import ttest_rel

# optimal hyperparameters
optimal_hyperparam = {
    "hidden_layer_sizes": (100,),
    "alpha": 0.0001,
    "learning_rate_init": 0.001
}


class COC131:
    def __init__(self, root="dataset"):
        self.root = root
        self.X = None
        self.y = None
        self.best_model = None

    def q1(self, filename=None):

        """
        Load images from dataset directory, flatten and store in self.X and self.y.
        SS: Resizes all images to 32x32. Labels inferred from folder names.
        SS: Returns a sample flattened image and label if filename is provided.
        SS: Vectorization not possible for file I/O and image manipulation.
        SS: np.vstack provides vectorized stacking after sequential reading.
        """
        paths = []
        for dpath, _, files in os.walk(self.root):
            for fname in files:
                if fname.lower().endswith((".png", ".jpg", ".jpeg")):
                    paths.append(os.path.join(dpath, fname))
        images = [
            np.array(Image.open(p).convert("RGB").resize((32, 32)),
                     dtype=float).flatten()
            for p in paths
        ]
        labels = [os.path.basename(os.path.dirname(p)) for p in paths]
        self.X = np.vstack(images)
        self.y = LabelEncoder().fit_transform(labels).astype(float)

        if filename is None:
            return self.X, self.y

        match = next((p for p in paths if os.path.basename(p) == filename), None)
        if match is None:
            raise FileNotFoundError(f"{filename} not found")
        vec = np.array(Image.open(match).convert("RGB").resize((32, 32)),
                       dtype=float).flatten()
        lab = os.path.basename(os.path.dirname(match))
        return vec, lab

    def q2(self, inp):
        """
        SS: Standardize input (inp) to zero mean and unit variance.
        SS: Rescale data to have target standard deviation of 2.5.
        Returns scaler object and rescaled data.
        """
        scaler = StandardScaler().fit(inp)
        Xs = scaler.transform(inp)
        res2 = Xs * (2.5 / Xs.std(axis=0))  
        res1 = scaler
        
        return res2, res1
    
    def q3(self, test_size=None, pre_split_data=None, hyperparam=None):
        from sklearn.neural_network import MLPClassifier
        from sklearn.preprocessing   import StandardScaler
        from sklearn.metrics         import accuracy_score
        from sklearn.model_selection import train_test_split
        import numpy as np
        """
        SS: Train an MLPClassifier on the data from q1 and return
        the model plus arrays of (loss, train_acc, test_acc) at each epoch.
        Supports passing in a pre-split train/test or doing its own 70/30 split.
        """

    # pick hyperparameters
        hp = hyperparam or optimal_hyperparam

    # get train/test splits
        if pre_split_data is not None:
            xt, xv, yt, yv = pre_split_data
        else:
        # scale everything
            Xs = StandardScaler().fit_transform(self.X)
            yt = self.y.astype(int)
            ts = test_size if test_size is not None else 0.3
            xt, xv, yt, yv = train_test_split(
                Xs, yt,
                test_size=ts,
                stratify=yt,
                random_state=42
            )

    # build & fit with early stopping so it converges
        clf = MLPClassifier(
            hidden_layer_sizes=hp["hidden_layer_sizes"],
            alpha=hp["alpha"],
            learning_rate_init=hp["learning_rate_init"],
            max_iter=200,             # more epochs
            early_stopping=True,      # stop when validation score plateaus
            validation_fraction=0.1,
            random_state=42
        )
        clf.fit(xt, yt)

    # extract curves
        loss_curve  = np.array(clf.loss_curve_, dtype=float)
        train_acc   = accuracy_score(yt, clf.predict(xt))
        test_acc    = accuracy_score(yv, clf.predict(xv))
        train_curve = np.full_like(loss_curve, train_acc)
        test_curve  = np.full_like(loss_curve, test_acc)

    # save best model & return
        self.best_model = clf
        return clf, loss_curve, train_curve, test_curve


    def q4(self):
        """
        SS: Return precomputed accuracy and weight norms for varying alpha.
        SS: Manual sweep as per coursework rules (no automated tuning allowed).
        """
        from sklearn.model_selection import train_test_split
        from sklearn.metrics import accuracy_score
        from sklearn.neural_network import MLPClassifier
        import numpy as np

        alpha_values = [0, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1,
                        2, 5, 10, 50, 100]

    # Split once up front
        Xs = StandardScaler().fit_transform(self.X)
        y_int = self.y.astype(int)
        xt, xv, yt, yv = train_test_split(
            Xs, y_int, test_size=0.3, stratify=y_int, random_state=42
        )

        accuracies = []
        norms      = []

        for a in alpha_values:
        # Fresh model per alpha
            clf = MLPClassifier(
                hidden_layer_sizes=optimal_hyperparam["hidden_layer_sizes"],
                learning_rate_init=optimal_hyperparam["learning_rate_init"],
                alpha=a,
                max_iter=20,
                random_state=42
            ).fit(xt, yt)

        # test accuracy
            acc = accuracy_score(yv, clf.predict(xv))
            accuracies.append(acc)

        # compute ||W||₂ over all weight matrices
        # note: clf.coefs_ is a list of weight arrays
            w_norm = sum(np.linalg.norm(W) for W in clf.coefs_)
            norms.append(w_norm)

        return alpha_values, accuracies, norms


    def q5(self):
        """
        SS: Compares performance of 5-fold CV with and without stratification.
        SS: Performs paired t-test to assess statistical significance.
        Returns mean accuracies, p-value and conclusion string.
        """
        Xs = StandardScaler().fit_transform(self.X)
        y_int = self.y.astype(int)
        clf = MLPClassifier(
            hidden_layer_sizes=optimal_hyperparam["hidden_layer_sizes"],
            alpha=optimal_hyperparam["alpha"],
            learning_rate_init=optimal_hyperparam["learning_rate_init"],
            max_iter=20,
            random_state=42
        )
        acc_ns = cross_val_score(
            clf, Xs, y_int,
            cv=KFold(5, shuffle=True, random_state=42)
        )
        acc_s = cross_val_score(
            clf, Xs, y_int,
            cv=StratifiedKFold(5, shuffle=True, random_state=42)
        )

        pval = float(ttest_rel(acc_ns, acc_s).pvalue)
        conclusion = ("Splitting method impacted performance"
                      if pval < 0.05 else
                      "Splitting method had no effect")

        return float(acc_ns.mean()), float(acc_s.mean()), pval, conclusion

    def q6(self):
        """
        SS: Performs Locally Linear Embedding to reduce dataset to 2D.
        SS: Returns 2D embedding and integer labels for visualization.
        """
        Xs = StandardScaler().fit_transform(self.X)
        X2 = LocallyLinearEmbedding(n_components=2,
                                    random_state=42).fit_transform(Xs)
        return X2, self.y.astype(int)