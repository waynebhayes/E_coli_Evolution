# Extension of E. _coli_ Project: new models & training methods

## Getting Started

### Setup
1. Make sure you are in the current directory (`mds_models_and_retraining/`)
2. Set up a virtual environment (optional):
    For MacOS or Linux:
    ```bash
    python3 -m venv .venv
    source .venv/bin/activate
    ```
    For Windows:
    ```bash
    python3 -m venv .venv
    .venv\Scripts\Activate.ps1
    ```
3. Install required packages
    ```bash
    pip install -r requirements.txt
    ```

### Running
Try a simple experiment: train the bilinear model with ALS and gradient descent and compare their outputs
```bash
python3 main.py --model bilinear_als --traits 2 --dataset all --loss mse
```
```bash
python3 main.py --model bilinear_gd --traits 2 --dataset all --loss mse
```
```bash
python multi_plot.py \
    --title "Bilinear model: ALS vs Gradient Descent on Full Dataset" \
    --out plots/multi_plot/bilinear_gd_vs_als.png \
    --panel "Bilinear ALS=outputs/bilinear_als/2_traits/all/mse/0/predictions.csv" \
    --panel "Bilinear GD=outputs/bilinear_gd/2_traits/all/mse/0/predictions.csv" \
    --show
```

### Code Map
| File/Directory | Purpose |
| :--- | :--- |
| `main.py` | Train and test a single model once |
| `run_many.py` | Train and test model(s) with multiple hyperparameter configurations |
| `multi_plot.py` | Plot a multi-paneled scatter plot of model predictions |
| `models/` | All models and their various training methods |
| `eda/` | Exploratory data analysis, including Principal Component Analysis |



More instructions on how to run these files can be found at the top of the files themselves.

## Main Changes

### Bilinear Model Changes
#### Two new ways to train Ran's bilinear model
1. **Alternating Least Squares (ALS)**: hold one matrix constant, then solve the other with least squares regression. Repeat this N times, alternating which one is constant.
    - This is only possible with the bilinear model because holding one matrix collapses the model into a fully linear one (like linear regression), which can be solved with least squares.
2. **Gradient Descent (GD)**: Learn both matrices at the same time by nudging weights in the direction that minimizes the the loss function. The direction is found by the gradient of the loss function.
    - This is the most common way modern ML models like neural networks are trained

Both training methods are orders of magnitude faster to train than the old simulated annealing approach. ALS usually finishes within a few seconds, while gradient descent usually finishes in under 1 minute.

#### New connectors for bilinear model
Instead of just having a dot product to combine the trait and environment vectors, you can choose between the following 4 connector functions with the bilinear_gd model (bilinear trained with gradient descent):
1. `dot`: Dot product; analagous to cos(θ)
    - θ is the angle between the trait and environment vectors
2. `one_minus_sin`: 1-sin(θ)
3. `cos_squared`: cos^2(θ)
4. `linear`: linear combination of mixed traits (`a*g1*e1 + b*g2*e2`) 
    - Here, (gene) trait vector = [`g1`, `g2`] and environment vector = [`e1`, `e2`]. `a` and `b` are learned weights.

To choose a connector during training, specify the `"connector"` as input to the bilinear_gd model with the `--inputs` argument.

Example:
```bash
python3 main.py --model bilinear_gd --traits 2 --dataset all --inputs '{"connector":"one_minus_sin"}'
```

**Idea**: It was hypothesized that the model was failing to accurately predict slow-grower E. coli bacteria because the dot product of two vectors has a very small range that produces values close to 0. Because it is analagous to cosine of the angle between the two vectors, those vectors have to be nearly perpendicular to produce near-zero values. By choosing connector functions that stay near zero for longer (like `1-sin(θ)` or `cos^2(θ)`), the hope was that the bilinear model would be more able to predict slow growth values. 

In practice, the perfromances from the various connectors were near identical, dissuading that hypothesis.

#### Model structure changes
There were three main additions to the bilinear mathematical model:
1. A bias term is added
    - The bilinear model now has a bias term for both of its matrix multiplications, meaning the matrix multiplication is now `WX+b` rather than just `WX`. This applies for both the bilinear_gd and bilinear_als models.
2. Regularization is added to the loss function
    - Regularization terms penalizes large weights in the weight matrices, guiding the model to learn simpler patterns rather than overfitting to the training data. There are separate regularization values for the environment and gene matrices.
3. The loss function can be switched out between MSE (Mean Squared Error) or MAPE (Mean Absolute Percentage Error).
    - The idea behind using MAPE is it more heavily penalizes large errors on small growth rates, because they are off by a larger percentage of their value. The hope was to improve predictions of small growth rates.

### New Nonlinear Models
1. Bi-encoder: instead of doing a single matrix multiplication at each leg of the bilinear model, swap those out with small neural networks (encoders).
    - Idea: keep the idea of learning small trait and environment vectors, but change how they are learned; use nonlinear encoders instead of linear matrix multiplications.
2. Bilinear-Piecewise: instead of doing a dot product between the trait and evironment vectors, multiply them across to create mixed traits, then do a piecewise combination of that mixed trait vector.
    - Idea: keep the linear trait and environment vectors, but combine them in new nonlinear ways
3. Bi-piecewise: Apply piecewise transformations to each gene and environment feature before passing them through the matrix multiplications.
    - Idea: Allow gene and environment features to have different effects at different value ranges while keeping the original bilinear interaction.

**Reason for nonlinear models**:

The only nonlinearity in a bilinear model is the fact that there is a dot product between the trait and environment vectors. This is similar to multiplying the input environments by the input genes.

However, if either input environments or input genes are constant, then the model collapses to a fully linear model. In the largest lab (Baumstark: 255 samples / 589 total), all environment conditions are constant across all 255 samples. This means that on Baumstark data, the model is fully linear.

When trying to just predict Baumstark data, the model does especially poorly. One hypothesis was that this could be improved by introducing nonlinear models that have more complex relationships between the genes inputs and predicted growth rate. The success of this experiment was somewhat limited.

### Data Changes
A standard pipeline for preprocessing, data splitting, and evaluation has been created, so all models can be more fairly trained, evaluated, and compared on the same data and train/test splits.

**Preprocessing**:
- Metadata columns are relabeled (for data analysis. They are not given to the models for training)
- Constant features are removed, since they offer no predictive power
- Missing values are handled (via 0-filling or mean-imputation from the training set)
- An optional subset of the top genes can be selected based on their correlation with log growth rate or LASSO
- Gene features are standardized and scaled using training-set statistics only (unless unprocessed data is requested).

**Splits/Evaluation**:
- Data is split by experiment rather than individual samples, ensuring all repeats of the same strain stay together to prevent data leakage.
    - In Baumstark data, each strain is repeated 3 times on the same environment, all with identical growth rates. These experiments are all kept on the same side to not give overoptimistic results.
- Two split schemes are available: 10-fold GroupKFold and a fixed 80/20 GroupShuffleSplit. All models use the same splits to ensure fair comparisons.
    - Since training on the Baumstark data is especially sensitive to the train/test split, Baumstark data is evaluated on the 10-fold GroupKFold split.
    - When running on the full dataset, the default is to run on the 80/20 split since it is less sensitive to the split, but this split can still be changed by specifying `--split-scheme` in `main.py`

A note about fair model comparisons:
- All models have hyperparameters that can be tuned (regularization, learning rate, etc.). In order to fairly compare models, it is best to run each model across multiple experiments to tune its hyperparameters, rather than relying on default values.
    - This can be done with `run_many.py`


## Data Problems
The dataset is very segmented by lab. The majority (87%) of the variance in growth rate is between labs rather than within labs. Furthermore, many labs report only 1 growth rate for all of their lab's samples. 

Because of these two factors, a model that knows which lab a given sample belongs to can achieve comparable accuracy to all of our models by simply predicting the mean growth rate of that lab's training data. We call this model a lab-mean baseline. It is worth noting that it is somewhat of an oracle because it has access to metadata that our models do not: the lab identifier. Note: this is different from `models/predict_mean.py`, which predicts the mean for the entire training dataset, not the mean per lab.

Our models do not have access to the lab during training or evaluation, but it is feasible to get a relatively accurate prediction of which lab a given sample came from just based on its gene expressions and environment conditions. Therefore, there is a concern that the models are learning the patterns of which lab samples belong to rather than a true predictive function mapping genes and environments to growth rates.

For more information on the dataset, run the various files in the `./eda/` folder, which runs an exploratory data analysis.

## Results and Conclusions
1. The new training methods are much faster at training the bilinear model while producing comparable performance.
2. The new nonlinear models like the Bi-Encodeer do seem to have slightly better performance than the bilinear models, but not to a large degree.
3. Overall, most new methods (training techniques, new connectors, nonlinear models) did not achieve large improvements on the predictive performance of the original bilinear model. They were not able to significantly beat out a lab-mean baseline.

For future work, it is probably ideal to choose a more curated dataset that is less fragmented by labs and one that has more samples to train on. While there may be some hidden signal within this dataset, the 589 samples do not allow the model to gain a deep understanding of how genes and environment impact growth rate, which is why it is not able to beat out a lab-mean baseline.

## Contributing
To create more models that can be run on the same pipeline, look at `./models/README.md`.

## Acknowledgements
This is a result of the work done by team 5 for UCI's MDS Capstone Project.
The work was done under Professor Wayne Hayes' supervision and guidance. 
This research is an extension of a research project initiated by Ran Wei.

This folder contains a tidier, improved version of the code from the original repository. 
The original repository can be found at https://github.com/bhavyaupadhyayy/ecoli-growth-capstone.
It contains several figures, progress reports, and some experiments that are not reported here.

Contributors:
- Ravi Shende
- Bhavya Upadhyay
- Sayan Andrews
- Ben Avny
- Tyler Crosbie