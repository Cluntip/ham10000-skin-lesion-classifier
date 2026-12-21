export interface ClassInfo {
  code: string
  name: string
  category: 'Malignant' | 'Pre-malignant' | 'Benign'
  malignant: boolean
  count: number
  share: number
  description: string
}

export const CLASSES: ClassInfo[] = [
  {
    code: 'akiec',
    name: 'Actinic Keratosis',
    category: 'Pre-malignant',
    malignant: true,
    count: 327,
    share: 3.27,
    description: 'Intraepithelial carcinoma / solar keratosis on sun-damaged skin.',
  },
  {
    code: 'bcc',
    name: 'Basal Cell Carcinoma',
    category: 'Malignant',
    malignant: true,
    count: 514,
    share: 5.13,
    description: 'Common epithelial skin cancer; rarely metastatic but locally invasive.',
  },
  {
    code: 'bkl',
    name: 'Benign Keratosis',
    category: 'Benign',
    malignant: false,
    count: 1099,
    share: 10.97,
    description: 'Seborrheic keratoses, solar lentigines, and lichen-planus-like keratoses.',
  },
  {
    code: 'df',
    name: 'Dermatofibroma',
    category: 'Benign',
    malignant: false,
    count: 115,
    share: 1.15,
    description: 'Rarest class (58x smaller than nv); fibrous benign skin nodule.',
  },
  {
    code: 'mel',
    name: 'Melanoma',
    category: 'Malignant',
    malignant: true,
    count: 1113,
    share: 11.11,
    description: 'Highest-risk malignancy; missed detection carries the highest clinical cost.',
  },
  {
    code: 'nv',
    name: 'Melanocytic Nevus',
    category: 'Benign',
    malignant: false,
    count: 6705,
    share: 66.95,
    description: 'Common benign mole; dominates 67% of HAM10000 and creates the accuracy trap.',
  },
  {
    code: 'vasc',
    name: 'Vascular Lesion',
    category: 'Benign',
    malignant: false,
    count: 142,
    share: 1.42,
    description: 'Angiomas, angiokeratomas, and pyogenic granulomas.',
  },
]

export const CLASS_ORDER = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc'] as const

export interface DemoSample {
  id: string
  title: string
  subtitle: string
  trueLabel: string
  trueCategory: string
  note: string
  imageUrl: string
}

export const DEMO_SAMPLES: DemoSample[] = [
  {
    id: 'melanoma_sample',
    title: 'Confirmed Melanoma',
    subtitle: 'True class: mel (Histopathology)',
    trueLabel: 'mel',
    trueCategory: 'Malignant',
    note: 'Irregular pigmented network with central blue-white veil. Both ResNet-50 models classify correctly with >93% confidence.',
    imageUrl: '/samples/melanoma_sample.jpg',
  },
  {
    id: 'failure_akiec_sample',
    title: 'Known Failure Case',
    subtitle: 'True class: akiec (Predicted as bcc)',
    trueLabel: 'akiec',
    trueCategory: 'Pre-malignant',
    note: 'Sun-damaged facial lesion misclassified as BCC. Total malignant probability remains >94%, preserving specialist referral.',
    imageUrl: '/samples/failure_akiec_sample.jpg',
  },
]

export interface ValidationRow {
  id: string
  label: string
  group: 'baseline' | 'neural'
  macroF1: number
  melRecall: number
  malignantRecall: number
  accuracy: number
  balancedAcc: number
  macroAuc: number
  paramsTotal: string
  paramsTrainable: string
  note: string
}

export const VALIDATION_LEADERBOARD: ValidationRow[] = [
  {
    id: 'model_c_final',
    label: 'Model C — ResNet-50 Fine-Tuned (Batch 64, 3-seed)',
    group: 'neural',
    macroF1: 0.610,
    melRecall: 0.617,
    malignantRecall: 0.742,
    accuracy: 0.765,
    balancedAcc: 0.664,
    macroAuc: 0.942,
    paramsTotal: '23,850,887',
    paramsTrainable: '4,722,695',
    note: 'Selected finalist (mean ± SD: 0.6096 ± 0.0038 across seeds 42/43/44, class_weight_power=0.5).',
  },
  {
    id: 'model_b_cached',
    label: 'Model B — ResNet-50 Frozen (Cached Ref)',
    group: 'neural',
    macroF1: 0.584,
    melRecall: 0.677,
    malignantRecall: 0.751,
    accuracy: 0.707,
    balancedAcc: 0.676,
    macroAuc: 0.938,
    paramsTotal: '23,850,887',
    paramsTrainable: '263,175',
    note: 'Transfer learning doubles macro-F1 over scratch CNN; supplies Model C initialization.',
  },
  {
    id: 'model_c_thresh',
    label: 'Model C + Safety Threshold (t = 0.20)',
    group: 'neural',
    macroF1: 0.560,
    melRecall: 0.850,
    malignantRecall: 0.853,
    accuracy: 0.632,
    balancedAcc: 0.635,
    macroAuc: 0.940,
    paramsTotal: '23,850,887',
    paramsTrainable: '4,722,695',
    note: 'Catches +39 additional melanomas (142/167) at 4.7 false alarms per extra melanoma.',
  },
  {
    id: 'mlp_baseline',
    label: 'MLP Baseline (128 units, 64 px)',
    group: 'baseline',
    macroF1: 0.391,
    melRecall: 0.180,
    malignantRecall: 0.365,
    accuracy: 0.706,
    balancedAcc: 0.363,
    macroAuc: 0.851,
    paramsTotal: '1,573,895',
    paramsTrainable: '1,573,895',
    note: 'High accuracy (70.6%) hides an 82% melanoma miss rate.',
  },
  {
    id: 'logreg_baseline',
    label: 'Logistic Regression Baseline (64 px)',
    group: 'baseline',
    macroF1: 0.319,
    melRecall: 0.246,
    malignantRecall: 0.406,
    accuracy: 0.637,
    balancedAcc: 0.308,
    macroAuc: 0.804,
    paramsTotal: '86,023',
    paramsTrainable: '86,023',
    note: 'Lower accuracy than majority class, but nearly triples macro-F1.',
  },
  {
    id: 'model_a',
    label: 'Model A — Custom CNN (From Scratch)',
    group: 'neural',
    macroF1: 0.262,
    melRecall: 0.820,
    malignantRecall: 0.727,
    accuracy: 0.463,
    balancedAcc: 0.383,
    macroAuc: 0.823,
    paramsTotal: '258,247',
    paramsTrainable: '258,247',
    note: 'Underfits under early stopping on noisy validation loss; over-predicts melanoma on moles.',
  },
  {
    id: 'majority_baseline',
    label: 'Majority Baseline (Always nv)',
    group: 'baseline',
    macroF1: 0.115,
    melRecall: 0.000,
    malignantRecall: 0.000,
    accuracy: 0.670,
    balancedAcc: 0.143,
    macroAuc: 0.500,
    paramsTotal: '0',
    paramsTrainable: '0',
    note: 'Scores 67% accuracy while missing every single malignant lesion.',
  },
]

export const THRESHOLD_CURVE = [
  { t: 0.05, melRecall: 0.946, melPrecision: 0.211, macroF1: 0.493, malignantRecall: 0.925 },
  { t: 0.10, melRecall: 0.916, melPrecision: 0.237, macroF1: 0.520, malignantRecall: 0.894 },
  { t: 0.15, melRecall: 0.880, melPrecision: 0.258, macroF1: 0.542, malignantRecall: 0.870 },
  { t: 0.20, melRecall: 0.850, melPrecision: 0.275, macroF1: 0.560, malignantRecall: 0.853 },
  { t: 0.25, melRecall: 0.808, melPrecision: 0.292, macroF1: 0.567, malignantRecall: 0.826 },
  { t: 0.30, melRecall: 0.766, melPrecision: 0.309, macroF1: 0.571, malignantRecall: 0.799 },
  { t: 0.35, melRecall: 0.719, melPrecision: 0.326, macroF1: 0.572, malignantRecall: 0.771 },
  { t: 0.40, melRecall: 0.671, melPrecision: 0.336, macroF1: 0.573, malignantRecall: 0.744 },
  { t: 0.45, melRecall: 0.635, melPrecision: 0.345, macroF1: 0.574, malignantRecall: 0.717 },
  { t: 0.50, melRecall: 0.617, melPrecision: 0.350, macroF1: 0.574, malignantRecall: 0.706 },
]

export interface ArchLayer {
  name: string
  output: string
  params: string
  trainable: boolean
  detail: string
}

export const MODEL_ARCHITECTURES: Record<'model_a' | 'model_b' | 'model_c', {
  code: string
  title: string
  subtitle: string
  owner: string
  totalParams: string
  trainableParams: string
  valMacroF1: string
  valMelRecall: string
  valAccuracy: string
  bestRunTime: string
  summary: string
  layers: ArchLayer[]
}> = {
  model_a: {
    code: 'Model A',
    title: 'Custom CNN from Scratch',
    subtitle: '4-Stage Convolutional Feature Extractor',
    owner: 'Ammar (builder) · Amr (7 T4 tuning runs) · Ghada (9 CPU ablations)',
    totalParams: '258,247',
    trainableParams: '258,247 (100%)',
    valMacroF1: '0.262',
    valMelRecall: '82.0%',
    valAccuracy: '46.3%',
    bestRunTime: '22.6 min (legacy) / ~10 min (cached)',
    summary: 'Compact baseline CNN with 3×3 convolutions and Global Average Pooling. Establishes the scratch benchmark before ImageNet transfer learning.',
    layers: [
      { name: 'Input RGB', output: '224 × 224 × 3', params: '0', trainable: false, detail: 'Shared load_image preprocessing scaled to [0, 1]' },
      { name: 'Conv2D(32, 3×3) + MaxPool', output: '112 × 112 × 32', params: '896', trainable: true, detail: '(3×3×3 + 1) × 32, ReLU, same padding' },
      { name: 'Conv2D(64, 3×3) + MaxPool', output: '56 × 56 × 64', params: '18,496', trainable: true, detail: '(3×3×32 + 1) × 64, ReLU, same padding' },
      { name: 'Conv2D(128, 3×3) + MaxPool', output: '28 × 28 × 128', params: '73,856', trainable: true, detail: '(3×3×64 + 1) × 128, ReLU, same padding' },
      { name: 'Conv2D(128, 3×3)', output: '28 × 28 × 128', params: '147,584', trainable: true, detail: '(3×3×128 + 1) × 128, ReLU, same padding' },
      { name: 'GlobalAveragePooling2D', output: '128', params: '0', trainable: false, detail: 'Spatial collapse avoids millions of Flatten weights' },
      { name: 'Dense(128, ReLU) + Dropout(0.3)', output: '128', params: '16,512', trainable: true, detail: '(128 + 1) × 128 + regularization' },
      { name: 'Dense(7, Softmax)', output: '7', params: '903', trainable: true, detail: '(128 + 1) × 7 mutually exclusive probabilities' },
    ],
  },
  model_b: {
    code: 'Model B',
    title: 'Frozen ResNet-50',
    subtitle: 'ImageNet Feature Extractor + Trainable Clinical Head',
    owner: 'Marwan (architect & T4 runs) · Youssef (ablation & eval)',
    totalParams: '23,850,887',
    trainableParams: '263,175 (1.1%)',
    valMacroF1: '0.584',
    valMelRecall: '67.7%',
    valAccuracy: '70.7%',
    bestRunTime: '13.1 min (cached T4)',
    summary: 'Doubles macro-F1 over Model A. Embeds RGB→BGR ImageNet rescaling inside the graph so exported inference matches training bit-for-bit.',
    layers: [
      { name: 'RGB Input + ImageNet Adapter', output: '224 × 224 × 3', params: '0', trainable: false, detail: 'In-graph RGB→BGR flip + Rescaling(255, ImageNet mean offset)' },
      { name: 'ResNet-50 Stem + Conv2–Conv4', output: '14 × 14 × 1,024', params: '8,589,184', trainable: false, detail: 'Frozen ImageNet weights; BatchNorm locked in inference mode' },
      { name: 'ResNet-50 Conv5 Stage (3 blocks)', output: '7 × 7 × 2,048', params: '14,998,528', trainable: false, detail: 'High-level semantic feature maps, frozen in Model B' },
      { name: 'GlobalAveragePooling2D', output: '2,048', params: '0', trainable: false, detail: 'Compresses spatial grid to 2,048 feature descriptors' },
      { name: 'Dense(128, ReLU)', output: '128', params: '262,272', trainable: true, detail: '(2,048 + 1) × 128 trainable projection' },
      { name: 'Dropout(0.30)', output: '128', params: '0', trainable: false, detail: 'Active in training only to prevent co-adaptation' },
      { name: 'Dense(7, Softmax)', output: '7', params: '903', trainable: true, detail: '(128 + 1) × 7 diagnostic class probabilities' },
    ],
  },
  model_c: {
    code: 'Model C',
    title: 'Fine-Tuned ResNet-50',
    subtitle: 'Selected Finalist — Last Residual Block Unfrozen',
    owner: 'Marwan (9-trial sweep + 3-seed finalist) · Youssef (compression & eval)',
    totalParams: '23,850,887',
    trainableParams: '4,722,695 (19.8%)',
    valMacroF1: '0.610 ± 0.004',
    valMelRecall: '61.7% ± 3.7%',
    valAccuracy: '76.5% ± 0.5%',
    bestRunTime: '6.8 min (batch 64, T4)',
    summary: 'Initialized from Model B weights, unfreezes conv5_block3 Conv2D layers at Adam lr=1e-5 with tempered class weights (power 0.5) and batch size 64.',
    layers: [
      { name: 'RGB Input + ImageNet Adapter', output: '224 × 224 × 3', params: '0', trainable: false, detail: 'Identical in-graph preprocessing for zero train/serve skew' },
      { name: 'ResNet-50 Stem through conv5_block2', output: '7 × 7 × 2,048', params: '19,128,192', trainable: false, detail: 'Frozen early/mid features + all BatchNorm layers stay frozen' },
      { name: 'conv5_block3_1_conv (1×1)', output: '7 × 7 × 512', params: '1,049,088', trainable: true, detail: '(1×1×2,048 + 1) × 512 — adapted to dermatoscopic texture' },
      { name: 'conv5_block3_2_conv (3×3)', output: '7 × 7 × 512', params: '2,359,808', trainable: true, detail: '(3×3×512 + 1) × 512 — pigment network & border geometry' },
      { name: 'conv5_block3_3_conv (1×1)', output: '7 × 7 × 2,048', params: '1,050,624', trainable: true, detail: '(1×1×512 + 1) × 2,048 — final residual expansion' },
      { name: 'GlobalAveragePooling2D', output: '2,048', params: '0', trainable: false, detail: 'Spatial descriptor pooling' },
      { name: 'Classifier Head (128 → Dropout → 7)', output: '7', params: '263,175', trainable: true, detail: 'Continues training from Model B head at lr = 1e-5' },
    ],
  },
}

export const MODEL_C_SWEEP = [
  { trial: 'batch_64 (3-seed winner)', phase: 'Batch Size', setting: 'bs=64, power=0.5, lr=1e-5', macroF1: 0.6137, melRecall: 0.6467, accuracy: 0.7670, minutes: 6.77, winner: true },
  { trial: 'batch_16', phase: 'Batch Size', setting: 'bs=16, power=0.5, lr=1e-5', macroF1: 0.6170, melRecall: 0.6108, accuracy: 0.7710, minutes: 9.22, winner: false },
  { trial: 'half_weights', phase: 'Class Weights', setting: 'power=0.5, bs=32', macroF1: 0.6110, melRecall: 0.5389, accuracy: 0.7650, minutes: 6.81, winner: false },
  { trial: 'dropout_15', phase: 'Regularization', setting: 'dropout=0.15, power=0.5', macroF1: 0.6104, melRecall: 0.4850, accuracy: 0.7750, minutes: 9.07, winner: false },
  { trial: 'uniform_weights', phase: 'Class Weights', setting: 'power=0.0, bs=32', macroF1: 0.6049, melRecall: 0.4491, accuracy: 0.7876, minutes: 6.95, winner: false },
  { trial: 'dropout_45', phase: 'Regularization', setting: 'dropout=0.45, power=0.5', macroF1: 0.5978, melRecall: 0.5150, accuracy: 0.7603, minutes: 6.89, winner: false },
  { trial: 'reference', phase: 'Learning Rate', setting: 'lr=1e-5, power=1.0', macroF1: 0.5897, melRecall: 0.6287, accuracy: 0.7230, minutes: 9.36, winner: false },
  { trial: 'lower_lr', phase: 'Learning Rate', setting: 'lr=3e-6, power=1.0', macroF1: 0.5763, melRecall: 0.6347, accuracy: 0.6791, minutes: 4.89, winner: false },
  { trial: 'higher_lr', phase: 'Learning Rate', setting: 'lr=3e-5, power=1.0', macroF1: 0.5658, melRecall: 0.5269, accuracy: 0.7310, minutes: 8.94, winner: false },
]

export const FINALIST_SEEDS = [
  { candidate: 'batch_64', s42: 0.6137, s43: 0.6063, s44: 0.6087, mean: 0.6096, std: 0.0038, melMean: 0.6168, accMean: 0.7652, selected: true },
  { candidate: 'batch_16', s42: 0.6170, s43: 0.6134, s44: 0.5877, mean: 0.6060, std: 0.0160, melMean: 0.5788, accMean: 0.7632, selected: false },
]

export const HEAD_WIDTH_STUDY = [
  {
    headUnits: 64,
    label: 'head_64',
    trainableParams: '131,591',
    bestEpoch: '8 / 13',
    minutes: 9.7,
    macroF1: 0.5238,
    accuracy: 0.6698,
    melRecall: 0.5868,
    valLoss: 0.8127,
    diagnosis: 'Underfitting',
    winner: false,
  },
  {
    headUnits: 128,
    label: 'head_128 (Ref)',
    trainableParams: '263,175',
    bestEpoch: '14 / 19',
    minutes: 13.1,
    macroF1: 0.5844,
    accuracy: 0.7071,
    melRecall: 0.6766,
    valLoss: 0.7226,
    diagnosis: 'Good fit · Winner',
    winner: true,
  },
  {
    headUnits: 256,
    label: 'head_256',
    trainableParams: '526,343',
    bestEpoch: '8 / 13',
    minutes: 9.6,
    macroF1: 0.5461,
    accuracy: 0.6598,
    melRecall: 0.7186,
    valLoss: 0.8054,
    diagnosis: 'Overfitting',
    winner: false,
  },
]

export const COMPRESSION_FALLBACK = [
  { mode: 'Keras (.keras)', size_mb: 96.06, macro_f1: 0.5743, accuracy: 0.6957, same_prediction: 1.0, cpu_ms: 92.7 },
  { mode: 'TFLite float32', size_mb: 95.04, macro_f1: 0.5746, accuracy: 0.6964, same_prediction: 0.9993, cpu_ms: 86.6 },
  { mode: 'TFLite float16', size_mb: 47.58, macro_f1: 0.5746, accuracy: 0.6964, same_prediction: 0.9993, cpu_ms: 87.7 },
  { mode: 'TFLite dynamic_int8', size_mb: 24.21, macro_f1: 0.5741, accuracy: 0.6984, same_prediction: 0.9734, cpu_ms: 100.0 },
]

export const TEAM_MEMBERS = [
  {
    name: 'Ammar',
    handle: 'AmmarKeon',
    role: 'Tech Lead & Baseline Engineer',
    owns: 'Problem formulation, YAML config architecture, src/train.py, sklearn baselines, Model A (Custom CNN), PR integration & final 3-seed release.',
    highlight: 'Built Model A (258k params) & baseline pipeline (LogReg 0.319, MLP 0.391).',
  },
  {
    name: 'Ghada',
    handle: 'ghadahamdy18',
    role: 'Data Engineer',
    owns: 'HAM10000 download & metadata audit, lesion-grouped 70/15/15 splitter, shared load_image preprocessing, uint8 cached pipeline & Model A ablations.',
    highlight: 'Cut warm epoch time by 87–89% and guaranteed zero lesion leakage across splits.',
  },
  {
    name: 'Marwan',
    handle: 'Marwan280',
    role: 'Model Architect',
    owns: 'Models B & C (ResNet-50 frozen & fine-tuned), hand parameter derivations, tf.GradientTape verification, 9-trial Model C sweep & 3-seed finalist handoff.',
    highlight: 'Pushed validation macro-F1 to 0.6096 ± 0.0038 with tempered class weights.',
  },
  {
    name: 'Amr',
    handle: 'Cluntip',
    role: 'Experimentation Engineer',
    owns: 'Experiment tracking framework, automated learning-curve & fit diagnosis, one-factor-at-a-time study runner, 7 Model A tuning studies & 2 Model B head-width architecture runs.',
    highlight: 'Pinpointed the CPU input bottleneck and proved head_128 beats 64 (underfit) & 256 (overfit).',
  },
  {
    name: 'Youssef',
    handle: 'Youssef Salama',
    role: 'Evaluation & Deployment Engineer',
    owns: 'Evaluation engine (confusion matrices, ROC/AUC, 20-error analysis), melanoma safety threshold sweep, TFLite quantization, Gradio demo & CI.',
    highlight: 'Boosted melanoma recall to 85.0% via t=0.20 and shrunk ResNet-50 4× via INT8.',
  },
]
