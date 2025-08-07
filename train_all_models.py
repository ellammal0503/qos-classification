# train_all_models.py
import pandas as pd
import numpy as np
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, accuracy_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, Bidirectional, Dropout
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import save_model


def prepare_data(path):
    df = pd.read_csv(path)

    # Save encoders
    le_ip_src = LabelEncoder()
    le_ip_dst = LabelEncoder()
    le_proto = LabelEncoder()
    le_qos = LabelEncoder()

    df['source_ip_enc'] = le_ip_src.fit_transform(df['source_ip'])
    df['destination_ip_enc'] = le_ip_dst.fit_transform(df['destination_ip'])
    df['protocol_enc'] = le_proto.fit_transform(df['protocol'])
    df['qos_class_enc'] = le_qos.fit_transform(df['qos_class'])

    os.makedirs("encoders", exist_ok=True)
    joblib.dump(le_ip_src, "encoders/le_ip_src.pkl")
    joblib.dump(le_ip_dst, "encoders/le_ip_dst.pkl")
    joblib.dump(le_proto, "encoders/le_proto.pkl")
    joblib.dump(le_qos, "encoders/le_qos.pkl")

    features = ['source_ip_enc', 'destination_ip_enc', 'protocol_enc',
                'packet_size', 'inter_arrival_time_ms', 'jitter_ms']
    X = df[features]
    y = df['qos_class_enc']
    return X, y, df, le_qos


def train_classical_models(X, y,le_qos):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    models = {
        "random_forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "svm": SVC(probability=True),
        "knn": KNeighborsClassifier()
    }

    os.makedirs("models", exist_ok=True)
    reports = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        joblib.dump(model, f"models/{name}.pkl")
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        
        # ✅ Decode class labels for human-readable report
        y_true_decoded = le_qos.inverse_transform(y_test)
        y_pred_decoded = le_qos.inverse_transform(y_pred)
        
        report = classification_report(y_true_decoded, y_pred_decoded, output_dict=True)
        reports[name] = {
            "accuracy": round(acc, 3),
            "classification_report": report
        }
        #reports[name] = classification_report(y_test, y_pred, output_dict=True)

    return reports


def train_deep_models(df, le_qos):
    df = df.reset_index(drop=True)
    features = ['source_ip_enc', 'destination_ip_enc', 'protocol_enc',
                'packet_size', 'inter_arrival_time_ms', 'jitter_ms']
    target = 'qos_class_enc'
    sequence_length = 5
    X_seq, y_seq = [], []

    for i in range(len(df) - sequence_length):
        seq = df[features].iloc[i:i+sequence_length].values
        label = df[target].iloc[i+sequence_length - 1]
        X_seq.append(seq)
        y_seq.append(label)

    X_seq = np.array(X_seq)
    y_seq = to_categorical(y_seq)
    X_train, X_test, y_train, y_test = train_test_split(X_seq, y_seq, test_size=0.2, random_state=42)

    # LSTM Model
    model_lstm = Sequential([
        LSTM(64, input_shape=(sequence_length, len(features))),
        Dropout(0.3),
        Dense(32, activation='relu'),
        Dense(y_train.shape[1], activation='softmax')
    ])
    model_lstm.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    model_lstm.fit(X_train, y_train, epochs=5, batch_size=32, validation_split=0.1, verbose=0)
    save_model(model_lstm, "models/lstm.h5")

    # BiLSTM Model
    model_bilstm = Sequential([
        Bidirectional(LSTM(64), input_shape=(sequence_length, len(features))),
        Dropout(0.3),
        Dense(32, activation='relu'),
        Dense(y_train.shape[1], activation='softmax')
    ])
    model_bilstm.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    model_bilstm.fit(X_train, y_train, epochs=5, batch_size=32, validation_split=0.1, verbose=0)
    save_model(model_bilstm, "models/bilstm.h5")

    return {"lstm": model_lstm.evaluate(X_test, y_test)[1],
            "bilstm": model_bilstm.evaluate(X_test, y_test)[1]}

from tensorflow.keras.layers import Embedding, Flatten, Concatenate, Input
from tensorflow.keras.models import Model

def train_ip_embedding_model(df):
    # Encode all fields as integers
    le_ip_src = LabelEncoder()
    le_ip_dst = LabelEncoder()
    le_proto = LabelEncoder()
    le_qos = LabelEncoder()

    df['src_enc'] = le_ip_src.fit_transform(df['source_ip'])
    df['dst_enc'] = le_ip_dst.fit_transform(df['destination_ip'])
    df['proto_enc'] = le_proto.fit_transform(df['protocol'])
    df['qos_enc'] = le_qos.fit_transform(df['qos_class'])

    X_ip_src = df['src_enc'].values
    X_ip_dst = df['dst_enc'].values
    X_proto = df['proto_enc'].values
    X_numeric = df[['packet_size', 'inter_arrival_time_ms', 'jitter_ms']].values
    y = to_categorical(df['qos_enc'].values)

    # Split
    X_train = {
        'src_input': X_ip_src,
        'dst_input': X_ip_dst,
        'proto_input': X_proto,
        'num_input': X_numeric
    }
    X_train, X_test, y_train, y_test = train_test_split(X_numeric, y, test_size=0.2, random_state=42)

    # Input Layers
    src_input = Input(shape=(1,), name='src_input')
    dst_input = Input(shape=(1,), name='dst_input')
    proto_input = Input(shape=(1,), name='proto_input')
    num_input = Input(shape=(3,), name='num_input')

    # Embedding Layers
    src_emb = Embedding(input_dim=len(le_ip_src.classes_), output_dim=8)(src_input)
    dst_emb = Embedding(input_dim=len(le_ip_dst.classes_), output_dim=8)(dst_input)
    proto_emb = Embedding(input_dim=len(le_proto.classes_), output_dim=4)(proto_input)

    # Flatten and concatenate
    src_flat = Flatten()(src_emb)
    dst_flat = Flatten()(dst_emb)
    proto_flat = Flatten()(proto_emb)
    merged = Concatenate()([src_flat, dst_flat, proto_flat, num_input])

    # Dense layers
    x = Dense(64, activation='relu')(merged)
    x = Dropout(0.3)(x)
    output = Dense(y.shape[1], activation='softmax')(x)

    model = Model(inputs=[src_input, dst_input, proto_input, num_input], outputs=output)
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

    model.fit([X_ip_src, X_ip_dst, X_proto, X_numeric], y, epochs=5, batch_size=32, validation_split=0.1, verbose=0)

    save_model(model, "models/ip_embed_model.h5")
    loss, acc = model.evaluate([X_ip_src, X_ip_dst, X_proto, X_numeric], y, verbose=0)
    return acc

'''
def train_all(csv_path):
    X, y, df, le_qos = prepare_data(csv_path)
    classical_report = train_classical_models(X, y)
    deep_scores = train_deep_models(df, le_qos)
    return {
        "message": "✅ All models trained and saved.",
        "classical": classical_report,
        "deep_learning_accuracy": deep_scores
    }
'''
def train_all(csv_path):
    X, y, df, le_qos = prepare_data(csv_path)
    classical_report = train_classical_models(X, y,le_qos)
    deep_scores = train_deep_models(df, le_qos)
    ip_embed_acc = train_ip_embedding_model(df)

    return {
        "message": "✅ All models trained and saved.",
        "classical": classical_report,
        "deep_learning_accuracy": {
            **deep_scores,
            "ip_embedding": ip_embed_acc
        }
    }


# To run standalone
if __name__ == "__main__":
    results = train_all("synthetic_5g_qos_dataset_10000.csv")
    print(results)
