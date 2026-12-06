## Shapley values using the SHAP package

Let's first remember intuitvely how a shap value is calculated.

- We have set of feature `F = {f1, f2, ..., fn}` and a model `M` that takes
  these features as input and outputs a prediction `y = M(F)`.
- We want to know how much each feature contributes to the prediction `y` **for
  a given instance $\mathbf{x} = (x_1, x_2, ..., x_n)$**, where $x_i$
  is the value of feature $f_i$ for that instance.

To get the contribution of a feature `fi`, what Shapley values do is to consider
all possible subsets of features `S` that do not contain `fi`, and compute the
difference in the model's prediction when `fi` is added to the subset `S`. The
Shapley value for feature `fi` is then the weighted average of these differences
over all possible subsets `S`.

If we use the exact formula of Shapley values, this is:

$$\phi_i = \sum_{S \subseteq F \setminus \{f_i\}} \frac{|S|! (|F| - |S| - 1)!}{|F|!} [M(S \cup \{f_i\}) - M(S)]$$

Let's be more concrete and take an example based on our dataset. We will use a
reduced number of features, just for simplicity. We will specifically choose a
set of features F with some numeric and some categorical features. For example,
let's say we have the following features:

> `F = {binary-age, workclass, hours-per-week, sex}`

where `binary-age`, `workclass`, and `sex` are categorical features, and
`hours-per-week` is a numeric feature.

And let's say we want to compute the Shapley value for the feature
`hours-per-week` for $\mathbf{x} = (\text{Older}, \text{Private}, 40, \text{Male})$.

So, we have:

$$F \setminus \{\text{hours-per-week}\} = \{\text{binary-age},\ \text{workclass},\ \text{sex}\}$$

And all the possible subsets of $F \setminus \{\text{hours-per-week}\}$ are:
- $\text{\{\}}$
- $\text{\{binary-age\}}$
- $\text{\{workclass\}}$
- $\text{\{sex\}}$
- $\text{\{binary-age, workclass\}}$
- $\text{\{binary-age, sex\}}$
- $\text{\{workclass, sex\}}$
- $\text{\{binary-age, workclass, sex\}}$

So now, let's say we are considering the subset $\text{S} = \{\text{binary-age, workclass}\}$. We would compute the model's prediction with and without the feature `hours-per-week`:

- $M(\text{S}) = M(\{\text{binary-age, workclass}\}) = M(\text{binary-age} =
  \text{Older}, \text{workclass} = \text{Private}, \text{hours-per-week} = ?,
  \text{sex} = ?)$

- $M(\text{S} \cup \text{\{hours-per-week\}}) = M(\{\text{binary-age, workclass,
  hours-per-week}\}) = M(\text{binary-age} = \text{Older}, \text{workclass} = \text{Private}, \text{hours-per-week} = 40, \text{sex} = ?)$

Now, the thing is that the model can't take fewer input features that it was
trained on. So:

- To compute $M(\text{S})$, we need to replace the missing features
  `hours-per-week` and `sex` with some value.

- To compute $M(\text{S} \cup \text{\{hours-per-week\}})$, we need to replace
  the missing feature `sex` with some value.

And here is where the SHAP package comes in. The package provides different ways
to handle these missing features. First, we will introduce some concepts that
the SHAP packages uses:

- **Interventional feature perturbation**: This is a method of replacing missing
  values with values from the background dataset.
- **Background dataset**: it is a sample of the data (usually the training data)
  that provides the provides the values used to fill in the missing features.
- **Masker**: it is the object that decides *how* the missing features are
  replaced (we say that the missing features are "masked"). In other words, it
  answers the question "what do we put in the `?`", so it defines what
  $M(\text{S})$ means. For example, when we pass a background dataset to an
  explainer, SHAP wraps it in a `shap.maskers.Independent` masker, which "masks
  out tabular features by integrating over the given background dataset".
- **Explainer**: it is the algorithm that goes through the subsets $\text{S}$
  and computes the sum of the formula. For example, `shap.explainers.Exact`
  goes through all the subsets, `shap.explainers.Permutation` samples some of
  them, and `shap.TreeExplainer` uses the structure of the trees to compute the
  sum efficiently.

So, the masker decides *which* number we are computing, and the explainer
decides *how* we compute it (and how exactly).

(... TODO: example ...)

For tree-based models, the SHAP package provides a
[`shap.TreeExplainer`](https://shap.readthedocs.io/en/latest/generated/shap.TreeExplainer.html#shap-treeexplainer),
which takes advantage of the tree structure to compute the Shapley values
efficiently. For giving a value to the missing features, it uses the
`tree_path_dependent` feature perturbation method, in which no background
dataset is required and the approach is to just follow the trees and use the
number of training examples that went down each leaf to represent the background
distribution.

Now, let's go to our case. We trained a `HistGradientBoostingClassifier` model,
which is a tree-based model and that natively supports categorical features with
no preprocessing needed. We just simply marked them as `dtype=category` and the
model handled them correctly.

So, with this, we should be able to compute the Shapley values for our model
using the `shap.TreeExplainer`. However, the problem with this explainer in our
case is that it does not handle categorical features correctly (features with
`dtype=category`). This is because, to follow the trees, the `TreeExplainer`
first converts each tree into its own internal format, in which every split is
of the form "if $x_{f} \leq \text{threshold}$, go left". But a categorical split
in a `HistGradientBoostingClassifier` is of the form "if $x_{f} \in \{\text{set
of categories}\}$, go left", and this set is stored in two extra fields of each
node: `is_categorical` and `bitset_idx`.

If we look at the code that does this conversion (in `shap/explainers/_tree.py`,
in the branch for `HistGradientBoostingClassifier`, shap 0.54.1), we can see
that it only reads the numeric threshold of each node:

```python
"thresholds": np.array([n[3] for n in nodes], dtype=np.float64),
```

and it never reads `is_categorical` nor `bitset_idx`. So every categorical split
is treated as if it were a numeric one. In our model, the numeric threshold of
the categorical nodes is always `0`, so SHAP follows the wrong branch in these
nodes, and it ends up computing the Shapley values of a different model. We can
check this with the additivity property: the base value plus the sum of the
Shapley values should be equal to the model's output, and in our case it is not.

Note that this problem is not specific to the `tree_path_dependent` method: the
conversion is done before choosing how to fill the missing features, so the
`interventional` method of the `TreeExplainer` is affected too.
