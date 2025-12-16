import os
import json
import time
import pika
import tensorflow as tf
from tensorflow.keras import layers, models

RABBIT_HOST = 'localhost'
MODEL_SAVE_DIR = 'models'
os.makedirs(MODEL_SAVE_DIR, exist_ok=True)

def kernel_size(cfg):
    k = cfg.get("kernel_size", 3)
    if isinstance(k, int):
        return (k, k)
    if isinstance(k, list) or isinstance(k, tuple):
        k = tuple(k)
        if len(k) == 2 and all(x > 0 for x in k):
            return k
    return (3, 3)

def filters(cfg):
    return int(cfg.get("filters", 32))

def build_model(arch_nodes):
    inputs = None
    x = None
    first_layer = True
    for node in arch_nodes:
        if "conv2d_cfg" in node:
            cfg = node["conv2d_cfg"]
            filters = filters(cfg)
            kernel_size = kernel_size(cfg)
            if first_layer:
                inputs = layers.Input(shape=(256, 256, 3))
                x = layers.Conv2D(filters, kernel_size, padding="same")(inputs)
                first_layer = False
            else:
                x = layers.Conv2D(filters, kernel_size, padding="same")(x)

        elif "activation_cfg" in node:
            fn = node["activation_cfg"].get("function_name", "relu")
            x = layers.Activation(fn)(x)

        elif "bn_cfg" in node:
            x = layers.BatchNormalization()(x)

        elif "max_pooling_cfg" in node:
            pool = node["max_pooling_cfg"].get("pool_size", 2)
            x = layers.MaxPooling2D(pool)(x)

        elif "dropout_cfg" in node:
            rate = node["dropout_cfg"].get("rate", 0.3)
            x = layers.Dropout(rate)(x)

    outputs = layers.Conv2D(1, (1, 1), activation="sigmoid")(x)
    model = models.Model(inputs, outputs)
    model.compile(optimizer="adam", loss="binary_crossentropy")
    return model

def train_model(data):
    job_id = data.get("jobId")
    arch = data.get("architectureNodes", [])
    model = build_model(arch)
    print(f"[Python] Training model for job: {job_id}")
    time.sleep(5)
    save_path = os.path.join(MODEL_SAVE_DIR, f'{job_id}_model.h5')
    model.save(save_path)
    print(f"[Python] Model saved to: {save_path}")

def callback(ch, method, properties, body):
    print("[Python] Received:", body)
    payload = json.loads(body)
    try:
        train_model(payload)
    except Exception as e:
        print("Error processing job:", e)
    ch.basic_ack(method.delivery_tag)

connection = pika.BlockingConnection(
    pika.ConnectionParameters(host=RABBIT_HOST)
)
channel = connection.channel()
channel.queue_declare(queue="training_queue")
print("[Python] Worker ready. Waiting for jobs...")
channel.basic_consume(queue='training_queue', on_message_callback=callback)
channel.start_consuming()
