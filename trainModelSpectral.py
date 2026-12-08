import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import obspy
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix
import random
import metrics as m

EPOCHS = 50
WINDOW_SIZE = 10000
WINDOW_CROSSOVER = 0.0
TEST_SIZE = 0.2 # percentage of data to test with (rest will train model)
random.seed(42)

FRAME_LEN = 256     # Samples per FFT frame
FRAME_STEP = 128    # Hop between frames

# Labels: 0=noise, 1=avalanche, 2=earthquake
NOISE_LABEL = 0
AVA_LABEL = 1
EQ_LABEL = 2

def load_mseed(file_path):
    """
    Load MiniSEED file and return the waveform data as a NumPy array.
    """
    try:
        st = obspy.read(file_path) # Read mseed file
    except Exception as e:
        raise RuntimeError(f"Error reading .mseed file")

    st.merge(method=1, fill_value=0)
    trace = st[0]
    data = trace.data.astype(np.float32)
    return data, trace.stats.sampling_rate

def create_windows(data):
    """
    Splits data into fixed-length windows
    """
    windows = []

    for i in range(0, len(data)-WINDOW_SIZE+1, int(WINDOW_SIZE*(1-WINDOW_CROSSOVER))):
        window = data[i:i+WINDOW_SIZE]
        
        # Normalize windows
        mean = np.mean(window)
        std = np.std(window)

        if std > 0:
            window = (window-mean)/std

        windows.append(window)

    return windows

def make_spectrograms(windows, batch_size=256):
    specs = []
    for i in range(0, len(windows), batch_size):
        x = tf.convert_to_tensor(windows[i:i+batch_size], dtype=tf.float32)
        stft = tf.signal.stft(
                x,
                frame_length=FRAME_LEN,
                frame_step=FRAME_STEP,
                fft_length=FRAME_LEN,
                window_fn=tf.signal.hann_window,
                )
        specs.append(tf.math.log(tf.abs(stft) + 1e-6).numpy())
    return np.concatenate(specs)[..., np.newaxis].astype(np.float32)

ava_files = []
with open("ava_files.txt", "r") as text:
    for line in text:
        ava_files.append(line[:-1]) # Make list of all ava files

random.shuffle(ava_files)

# Split up avalanche data into training and testing sets
ava_train_set = ava_files[0:int(0.7*len(ava_files))]
ava_test_set = ava_files[int(0.7*len(ava_files)):int(0.9*len(ava_files))]
ava_val_set = ava_files[int(0.9*len(ava_files)):]

print(f"# of avalanche training files: {len(ava_train_set)}")
print(f"# of avalanche testing files: {len(ava_test_set)}")
print(f"# of avalanche validation files: {len(ava_val_set)}\n")

eq_files = []
with open("eq_files.txt", "r") as text:
    for line in text:
        eq_files.append(line[:-1]) # Make list of all eq files

random.shuffle(eq_files)

# Split up earthquake data into training and testing sets
eq_train_set = eq_files[0:int(0.7*len(eq_files))]
eq_test_set = eq_files[int(0.7*len(eq_files)):int(0.9*len(eq_files))]
eq_val_set = eq_files[int(0.9*len(eq_files)):]

print(f"# of earthquake training files: {len(eq_train_set)}")
print(f"# of earthquake testing files: {len(eq_test_set)}")
print(f"# of earthquake validation files: {len(eq_val_set)}\n")

noise_files = []
with open("noise_files.txt", "r") as text:
    for line in text:
        noise_files.append(line[:-1]) # Make list of all noise files

random.shuffle(noise_files)

# Split up noise data into training and testing sets
noise_train_set = noise_files[0:int(0.7*len(noise_files))]
noise_test_set = noise_files[int(0.7*len(noise_files)):int(0.9*len(noise_files))]
noise_val_set = noise_files[int(0.9*len(noise_files)):]

print(f"# of noise training files: {len(noise_train_set)}")
print(f"# of noise testing files: {len(noise_test_set)}")
print(f"# of noise validation files: {len(noise_val_set)}")


# Acquire training data from all three sets
ava_train_data, ava_train_samplerate = [], []
for file in ava_train_set:
    [data, samplerate] = load_mseed(file)
    ava_train_data.append(data)
    ava_train_samplerate.append(samplerate)

eq_train_data, eq_train_samplerate = [], []
for file in eq_train_set:
    [data, samplerate] = load_mseed(file)
    eq_train_data.append(data)
    eq_train_samplerate.append(samplerate)

noise_train_data, noise_train_samplerate = [], []
for file in noise_train_set:
    [data, samplerate] = load_mseed(file)
    noise_train_data.append(data)
    noise_train_samplerate.append(samplerate)

# Acquire testing data from all three sets
ava_test_data, ava_test_samplerate = [], []
for file in ava_test_set:
    [data, samplerate] = load_mseed(file)
    ava_test_data.append(data)
    ava_test_samplerate.append(samplerate)

eq_test_data, eq_test_samplerate = [], []
for file in eq_test_set:
    [data, samplerate] = load_mseed(file)
    eq_test_data.append(data)
    eq_test_samplerate.append(samplerate)

noise_test_data, noise_test_samplerate = [], []
for file in noise_test_set:
    [data, samplerate] = load_mseed(file)
    noise_test_data.append(data)
    noise_test_samplerate.append(samplerate)

# Acquire validation data from all three sets
ava_val_data, ava_val_samplerate = [], []
for file in ava_val_set:
    [data, samplerate] = load_mseed(file)
    ava_val_data.append(data)
    ava_val_samplerate.append(samplerate)

eq_val_data, eq_val_samplerate = [], []
for file in eq_val_set:
    [data, samplerate] = load_mseed(file)
    eq_val_data.append(data)
    eq_val_samplerate.append(samplerate)

noise_val_data, noise_val_samplerate = [], []
for file in noise_val_set:
    [data, samplerate] = load_mseed(file)
    noise_val_data.append(data)
    noise_val_samplerate.append(samplerate)

# Verify all sample rates are the same
all_rates = set(ava_train_samplerate + eq_train_samplerate + noise_train_samplerate
                + ava_test_samplerate + eq_test_samplerate + noise_test_samplerate
                + ava_val_samplerate + eq_val_samplerate + noise_val_samplerate)
print("\nSample rates in data:", all_rates)

# Create windows of training data
train_windows, train_labels = [],[]
for i in range(len(ava_train_data)):
    windows = create_windows(ava_train_data[i])
    for window in windows: 
        train_windows.append(window)
        train_labels.append(AVA_LABEL)
for i in range(len(eq_train_data)):
    windows = create_windows(eq_train_data[i])
    for window in windows:
        train_windows.append(window)
        train_labels.append(EQ_LABEL)
for i in range(len(noise_train_data)):
    windows = create_windows(noise_train_data[i])
    for window in windows:
        train_windows.append(window)
        train_labels.append(NOISE_LABEL)

train_windows = np.array(train_windows, dtype=np.float32)
train_labels = np.array(train_labels, dtype=np.int32)

# Create windows of testing data
test_windows, test_labels = [],[]
for i in range(len(ava_test_data)):
    windows = create_windows(ava_test_data[i])
    for window in windows:
        test_windows.append(window)
        test_labels.append(AVA_LABEL)
for i in range(len(eq_test_data)):
    windows = create_windows(eq_test_data[i])
    for window in windows:
        test_windows.append(window)
        test_labels.append(EQ_LABEL)
for i in range(len(noise_test_data)):
    windows = create_windows(noise_test_data[i])
    for window in windows:
        test_windows.append(window)
        test_labels.append(NOISE_LABEL)

test_windows = np.array(test_windows, dtype=np.float32)
test_labels = np.array(test_labels, dtype=np.int32)

# Create windows of validation data
val_windows, val_labels = [],[]
for i in range(len(ava_val_data)):
    windows = create_windows(ava_val_data[i])
    for window in windows:
        val_windows.append(window)
        val_labels.append(AVA_LABEL)
for i in range(len(eq_val_data)):
    windows = create_windows(eq_val_data[i])
    for window in windows:
        val_windows.append(window)
        val_labels.append(EQ_LABEL)
for i in range(len(noise_val_data)):
    windows = create_windows(noise_val_data[i])
    for window in windows:
        val_windows.append(window)
        val_labels.append(NOISE_LABEL)

val_windows = np.array(val_windows, dtype=np.float32)
val_labels = np.array(val_labels, dtype=np.int32)


# Make spectrograms
train_spec = make_spectrograms(train_windows)
val_spec = make_spectrograms(val_windows)
test_spec = make_spectrograms(test_windows)
print("Spectrogram shape:", train_spec.shape)

spec_mean = train_spec.mean(axis=(0,1), keepdims=True)
spec_std = train_spec.std(axis=(0,1), keepdims=True) + 1e-6

train_spec = (train_spec - spec_mean) / spec_std
val_spec = (val_spec - spec_mean) / spec_std
test_spec = (test_spec - spec_mean) / spec_std

np.savez("spec_norm.npz", mean=spec_mean, std=spec_std,
         frame_len=FRAME_LEN, frame_step=FRAME_STEP)


# Implement Class Imbalance
w = compute_class_weight('balanced', classes=np.unique(train_labels), y=train_labels)
class_weight = dict(enumerate(w))

print("Class Weights:", class_weight)

callbacks = [

    # Stop training if validation loss stops improving
    tf.keras.callbacks.EarlyStopping(
        monitor="val_avalanche_F1",
        mode="max",
        patience=10, 
        restore_best_weights=True,
        verbose=1
    ),
    
    # Save the best model
    tf.keras.callbacks.ModelCheckpoint(
        filepath="seismic_model_spec.keras",
        monitor="val_avalanche_F1",
        mode="max",
        save_best_only=True,
        verbose=1
    ),

    # Reduce learning rate when progress plateaus
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_avalanche_F1",
        mode="max",
        factor=0.5, 
        patience=7,
        min_lr=0.00001,
        verbose=1
    )
]

# Create model
model = tf.keras.Sequential([
    
    tf.keras.layers.Input(shape=train_spec.shape[1:]),

    tf.keras.layers.Conv2D(8, 3, strides=2, padding="same", activation="relu"),
    tf.keras.layers.Conv2D(16, 3, padding="same", activation="relu"),
    tf.keras.layers.MaxPooling2D(2),
    tf.keras.layers.Conv2D(32, 3, padding="same", activation="relu"),

    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dense(32, activation="relu"),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(3, activation="softmax"),
])

# Compile model
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy",
             m.ClassF1(class_id=NOISE_LABEL, name="noise_F1"),
             m.ClassF1(class_id=AVA_LABEL, name="avalanche_F1"),
             m.ClassF1(class_id=EQ_LABEL, name="earthquake_F1")],
)

# Train model
history = model.fit(
    train_spec,
    train_labels,
    epochs=EPOCHS,
    batch_size=32,
    validation_data=(val_spec,val_labels),
    class_weight=class_weight,
    callbacks=callbacks,
)

# Evaluate model
loss, accuracy, noise_F1, avalanche_F1, earthquake_F1 = model.evaluate(test_spec, test_labels)

print("Test accuracy:", accuracy)
print("Loss:", loss)
print("Avalanche F1:", avalanche_F1)
print("Earthquake F1:", earthquake_F1)
print("Noise F1:", noise_F1)

# Evaluate model based on class not accuracy
pred = model.predict(test_spec).argmax(axis=1)

print(classification_report(test_labels, pred, target_names=['Noise', 'Avalanche', 'Earthquake']))
print(confusion_matrix(test_labels,pred))

# Plot F1 metrics over epochs
f1_names = [k for k in history.history if k.endswith("_F1") and not k.startswith("val_")]

plt.figure(figsize=(8,5))
for name in f1_names:
    line, = plt.plot(history.history[name], label=f"train {name}")
    plt.plot(history.history[f"val_{name}"], "--", color=line.get_color(), label=f"val {name}")

train_plot = "f1GraphSpec.png"
plt.xlabel("Epoch")
plt.ylabel("F1")
plt.ylim(0, 1)
plt.title("F1 per class over training")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig(train_plot, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved training plot to {train_plot}")
