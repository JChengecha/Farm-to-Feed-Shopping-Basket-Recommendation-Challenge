"""
Neural Network Models for Farm to Feed Shopping Basket Recommendation
"""

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, callbacks
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import mean_absolute_error, roc_auc_score
import pickle


class TabularNeuralNetwork:
    """
    Deep Neural Network for tabular data with custom architecture.
    Supports both regression and classification tasks.
    """
    
    def __init__(self, task='regression', input_dim=None, learning_rate=0.001):
        """
        Initialize neural network.
        
        Args:
            task: 'regression' or 'classification'
            input_dim: Number of input features
            learning_rate: Learning rate for optimizer
        """
        self.task = task
        self.input_dim = input_dim
        self.learning_rate = learning_rate
        self.model = None
        self.scaler = StandardScaler()
        self.history = None
        
    def build_model(self, input_dim):
        """
        Build neural network architecture.
        
        Architecture:
        - Input layer
        - BatchNormalization
        - Dense(256) -> ReLU -> Dropout(0.3)
        - Dense(128) -> ReLU -> Dropout(0.3)
        - Dense(64) -> ReLU -> Dropout(0.2)
        - Dense(32) -> ReLU
        - Output layer
        """
        inputs = layers.Input(shape=(input_dim,))
        
        # Batch normalization on input
        x = layers.BatchNormalization()(inputs)
        
        # First hidden layer
        x = layers.Dense(256, activation='relu', 
                        kernel_regularizer=keras.regularizers.l2(0.001))(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.3)(x)
        
        # Second hidden layer
        x = layers.Dense(128, activation='relu',
                        kernel_regularizer=keras.regularizers.l2(0.001))(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.3)(x)
        
        # Third hidden layer
        x = layers.Dense(64, activation='relu',
                        kernel_regularizer=keras.regularizers.l2(0.001))(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.2)(x)
        
        # Fourth hidden layer
        x = layers.Dense(32, activation='relu')(x)
        
        # Output layer
        if self.task == 'regression':
            outputs = layers.Dense(1, activation='linear')(x)
            loss = 'mse'
            metrics = ['mae']
        else:  # classification
            outputs = layers.Dense(1, activation='sigmoid')(x)
            loss = 'binary_crossentropy'
            metrics = ['AUC']
        
        model = models.Model(inputs=inputs, outputs=outputs)
        
        # Compile model
        optimizer = keras.optimizers.Adam(learning_rate=self.learning_rate)
        model.compile(optimizer=optimizer, loss=loss, metrics=metrics)
        
        return model
    
    def fit(self, X_train, y_train, X_val=None, y_val=None, 
            epochs=100, batch_size=1024, verbose=1):
        """
        Train the neural network.
        
        Args:
            X_train: Training features
            y_train: Training targets
            X_val: Validation features
            y_val: Validation targets
            epochs: Number of training epochs
            batch_size: Batch size
            verbose: Verbosity level
        """
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        
        if X_val is not None:
            X_val_scaled = self.scaler.transform(X_val)
            validation_data = (X_val_scaled, y_val)
        else:
            validation_data = None
        
        # Build model if not already built
        if self.model is None:
            self.input_dim = X_train.shape[1]
            self.model = self.build_model(self.input_dim)
        
        # Callbacks
        callback_list = [
            callbacks.EarlyStopping(
                monitor='val_loss' if validation_data else 'loss',
                patience=15,
                restore_best_weights=True,
                verbose=1
            ),
            callbacks.ReduceLROnPlateau(
                monitor='val_loss' if validation_data else 'loss',
                factor=0.5,
                patience=5,
                min_lr=1e-7,
                verbose=1
            )
        ]
        
        # Train
        self.history = self.model.fit(
            X_train_scaled, y_train,
            validation_data=validation_data,
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callback_list,
            verbose=verbose
        )
        
        return self.history
    
    def predict(self, X):
        """Make predictions."""
        X_scaled = self.scaler.transform(X)
        predictions = self.model.predict(X_scaled, verbose=0)
        
        if self.task == 'regression':
            return predictions.flatten()
        else:
            return predictions.flatten()  # Already probabilities for classification
    
    def evaluate(self, X, y):
        """Evaluate model performance."""
        predictions = self.predict(X)
        
        if self.task == 'regression':
            mae = mean_absolute_error(y, predictions)
            return {'mae': mae}
        else:
            auc = roc_auc_score(y, predictions)
            return {'auc': auc}
    
    def save(self, filepath):
        """Save model and scaler."""
        self.model.save(f'{filepath}_model.h5')
        with open(f'{filepath}_scaler.pkl', 'wb') as f:
            pickle.dump(self.scaler, f)
    
    def load(self, filepath):
        """Load model and scaler."""
        self.model = keras.models.load_model(f'{filepath}_model.h5')
        with open(f'{filepath}_scaler.pkl', 'rb') as f:
            self.scaler = pickle.load(f)


class EntityEmbeddingNN:
    """
    Neural Network with entity embeddings for categorical features.
    Useful for high-cardinality features like customer_id and product_id.
    """
    
    def __init__(self, task='regression', embedding_configs=None, learning_rate=0.001):
        """
        Initialize entity embedding neural network.
        
        Args:
            task: 'regression' or 'classification'
            embedding_configs: Dict with embedding configurations
                Example: {
                    'customer_id': {'vocab_size': 1000, 'embedding_dim': 32},
                    'product_id': {'vocab_size': 500, 'embedding_dim': 16}
                }
            learning_rate: Learning rate
        """
        self.task = task
        self.embedding_configs = embedding_configs or {}
        self.learning_rate = learning_rate
        self.model = None
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.history = None
    
    def build_model(self, numeric_input_dim):
        """Build model with embeddings and numeric inputs."""
        # Numeric inputs
        numeric_inputs = layers.Input(shape=(numeric_input_dim,), name='numeric_input')
        numeric_features = layers.BatchNormalization()(numeric_inputs)
        
        # Embedding inputs
        embedding_outputs = []
        embedding_inputs = {}
        
        for feature, config in self.embedding_configs.items():
            # Create input layer for this categorical feature
            cat_input = layers.Input(shape=(1,), name=f'{feature}_input')
            embedding_inputs[feature] = cat_input
            
            # Create embedding
            embedding = layers.Embedding(
                input_dim=config['vocab_size'],
                output_dim=config['embedding_dim'],
                name=f'{feature}_embedding'
            )(cat_input)
            
            # Flatten embedding
            embedding = layers.Flatten()(embedding)
            embedding_outputs.append(embedding)
        
        # Concatenate all features
        if embedding_outputs:
            all_features = layers.concatenate([numeric_features] + embedding_outputs)
        else:
            all_features = numeric_features
        
        # Hidden layers
        x = layers.Dense(256, activation='relu',
                        kernel_regularizer=keras.regularizers.l2(0.001))(all_features)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.3)(x)
        
        x = layers.Dense(128, activation='relu',
                        kernel_regularizer=keras.regularizers.l2(0.001))(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.3)(x)
        
        x = layers.Dense(64, activation='relu')(x)
        x = layers.Dropout(0.2)(x)
        
        x = layers.Dense(32, activation='relu')(x)
        
        # Output layer
        if self.task == 'regression':
            outputs = layers.Dense(1, activation='linear', name='output')(x)
            loss = 'mse'
            metrics = ['mae']
        else:
            outputs = layers.Dense(1, activation='sigmoid', name='output')(x)
            loss = 'binary_crossentropy'
            metrics = ['AUC']
        
        # Create model with multiple inputs
        all_inputs = [numeric_inputs] + list(embedding_inputs.values())
        model = models.Model(inputs=all_inputs, outputs=outputs)
        
        optimizer = keras.optimizers.Adam(learning_rate=self.learning_rate)
        model.compile(optimizer=optimizer, loss=loss, metrics=metrics)
        
        return model, embedding_inputs.keys()
    
    def prepare_data(self, X, categorical_features=None, fit=False):
        """Prepare data with embeddings."""
        categorical_features = categorical_features or []
        
        # Separate numeric and categorical
        numeric_cols = [col for col in X.columns if col not in categorical_features]
        X_numeric = X[numeric_cols].values
        
        # Scale numeric
        if fit:
            X_numeric_scaled = self.scaler.fit_transform(X_numeric)
        else:
            X_numeric_scaled = self.scaler.transform(X_numeric)
        
        # Encode categorical
        X_dict = {'numeric_input': X_numeric_scaled}
        
        for feature in categorical_features:
            if feature in X.columns:
                if fit:
                    self.label_encoders[feature] = LabelEncoder()
                    encoded = self.label_encoders[feature].fit_transform(X[feature].fillna('missing'))
                else:
                    # Handle unseen categories
                    encoded = []
                    for val in X[feature].fillna('missing'):
                        try:
                            encoded.append(self.label_encoders[feature].transform([val])[0])
                        except ValueError:
                            encoded.append(0)  # Unknown category
                    encoded = np.array(encoded)
                
                X_dict[f'{feature}_input'] = encoded
        
        return X_dict
    
    def fit(self, X, y, categorical_features=None, X_val=None, y_val=None,
            epochs=100, batch_size=1024, verbose=1):
        """Train the model."""
        # Prepare training data
        X_train_dict = self.prepare_data(X, categorical_features, fit=True)
        
        # Prepare validation data
        if X_val is not None:
            X_val_dict = self.prepare_data(X_val, categorical_features, fit=False)
            validation_data = (X_val_dict, y_val)
        else:
            validation_data = None
        
        # Build model
        numeric_dim = X_train_dict['numeric_input'].shape[1]
        self.model, self.categorical_features = self.build_model(numeric_dim)
        
        # Callbacks
        callback_list = [
            callbacks.EarlyStopping(
                monitor='val_loss' if validation_data else 'loss',
                patience=15,
                restore_best_weights=True,
                verbose=1
            ),
            callbacks.ReduceLROnPlateau(
                monitor='val_loss' if validation_data else 'loss',
                factor=0.5,
                patience=5,
                min_lr=1e-7,
                verbose=1
            )
        ]
        
        # Train
        self.history = self.model.fit(
            X_train_dict, y,
            validation_data=validation_data,
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callback_list,
            verbose=verbose
        )
        
        return self.history
    
    def predict(self, X, categorical_features=None):
        """Make predictions."""
        X_dict = self.prepare_data(X, categorical_features, fit=False)
        predictions = self.model.predict(X_dict, verbose=0)
        return predictions.flatten()


if __name__ == "__main__":
    # Example usage
    print("Neural Network Models for Tabular Data")
    print("=" * 50)
    
    # Create dummy data
    np.random.seed(42)
    X_train = pd.DataFrame(np.random.randn(1000, 50))
    y_train_reg = np.random.randn(1000)
    y_train_class = np.random.randint(0, 2, 1000)
    
    X_val = pd.DataFrame(np.random.randn(200, 50))
    y_val_reg = np.random.randn(200)
    y_val_class = np.random.randint(0, 2, 200)
    
    # Test regression model
    print("\nTesting Regression Model...")
    reg_model = TabularNeuralNetwork(task='regression')
    reg_model.fit(X_train, y_train_reg, X_val, y_val_reg, epochs=10, verbose=0)
    reg_metrics = reg_model.evaluate(X_val, y_val_reg)
    print(f"Validation MAE: {reg_metrics['mae']:.4f}")
    
    # Test classification model
    print("\nTesting Classification Model...")
    class_model = TabularNeuralNetwork(task='classification')
    class_model.fit(X_train, y_train_class, X_val, y_val_class, epochs=10, verbose=0)
    class_metrics = class_model.evaluate(X_val, y_val_class)
    print(f"Validation AUC: {class_metrics['auc']:.4f}")
    
    print("\nNeural network models tested successfully!")
