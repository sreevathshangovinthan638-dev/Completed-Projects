# Research model card

The validation-selected PAD head is pad_efficientnet_quality_full_43. It has 148,998 trainable parameters. The frozen EfficientNetB0 encoder is separate. The model predicts ACK, BCC, MEL, NEV, SCC or SEK on PAD-like photographs. It cannot estimate disease onset or provide a clinical diagnosis. The dashboard displays malignant-class probability only for explicitly binary heads.

Each branch maps its available information to 96 features. The gated head computes image + sigmoid(gate) × (clinical − image). The gate sees both vectors, the fraction of fields present and the quality heuristic. With no clinical fields the weight is zero. Dropout removes the clinical branch on about 20% of training examples in the missing and quality variants. The attention comparator attends over two modality vectors. The archived TensorFlow prototype attends over ViT patches.

A single validation temperature minimizes negative log likelihood. Thirty stochastic head passes estimate variance and entropy. Selection uses the validation 90th entropy percentile. The widget also abstains on poor quality or a flagged confidence, energy or feature-distance score above its validation 95th percentile. Reported coverage measures the entropy rule alone. Heatmaps and field-level Shapley estimates only describe model behavior.

Only run on authorized research data. The checkpoint is local, depends on the matching preprocessing bundle and encoder, and has limited sensitivity for some classes.

## Reliability extension

See the [patient-wise study](RELIABILITY.md) for six-fold evaluation, split conformal sets, paired statistics and explanation sanity checks. The additional conformal fit is separate from dashboard inference. Grad-CAM++ showed weak sensitivity to classifier randomization.
