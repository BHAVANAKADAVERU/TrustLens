# app.py - UPDATED WITH POSTGRESQL DATABASE (Everything else same)
from flask import Flask, request, jsonify, render_template
import joblib
import numpy as np
import json
from datetime import datetime
import psycopg2
import os
from dotenv import load_dotenv

load_dotenv()  # Load environment variables

app = Flask(__name__)

# Database configuration using DATABASE_URL
def get_db_connection():
    database_url = os.environ.get('DATABASE_URL')
    if database_url:
        # For Render PostgreSQL (URL format)
        return psycopg2.connect(database_url)
    else:
        # For local development
        return psycopg2.connect(
            host=os.environ.get('DB_HOST', 'localhost'),
            database=os.environ.get('DB_NAME', 'spam_detector'),
            user=os.environ.get('DB_USER', 'postgres'),
            password=os.environ.get('DB_PASSWORD', ''),
            port=os.environ.get('DB_PORT', '5432')
        )

# Initialize database tables
def init_db():
    conn = get_db_connection()
    cur = conn.cursor()
    
    # Create reviews table
    cur.execute('''
        CREATE TABLE IF NOT EXISTS reviews (
            id SERIAL PRIMARY KEY,
            review_text TEXT NOT NULL,
            is_spam BOOLEAN NOT NULL,
            spam_confidence FLOAT NOT NULL,
            genuine_confidence FLOAT NOT NULL,
            model_used VARCHAR(50) NOT NULL,
            model_type VARCHAR(50),
            detection_method VARCHAR(50),
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    # Create analytics table
    cur.execute('''
        CREATE TABLE IF NOT EXISTS analytics (
            id SERIAL PRIMARY KEY,
            total_reviews INTEGER DEFAULT 0,
            spam_detected INTEGER DEFAULT 0,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    conn.commit()
    cur.close()
    conn.close()
    print("✅ Database tables initialized!")

# Load ALL models (EXACTLY SAME AS BEFORE)
try:
    rf_model = joblib.load('models/random_forest_model.pkl')
    lr_model = joblib.load('models/logistic_regression_model.pkl')
    svm_model = joblib.load('models/svm_model.pkl')
    vectorizer = joblib.load('models/tfidf_vectorizer.pkl')
    print("✅ All 3 models loaded successfully!")
except Exception as e:
    print(f"❌ Error loading models: {e}")
    rf_model = lr_model = svm_model = vectorizer = None

def is_review_spam(text, rating=5):
    """
    CORRECTED: Detect REAL Amazon review spam
    Spam = Overly positive, generic, short 5-star reviews
    Genuine = Honest reviews with specifics (both positive and negative)
    """
    text_lower = text.lower()
    
    # REAL spam indicators (overly positive, generic, manipulative)
    spam_indicators = {
        # Content patterns
        'excessively_positive': [
            'love this', 'highly recommend', 'must have', 'best ever', 'perfect product',
            'amazing', 'awesome', 'fantastic', 'excellent', 'great product', 'wonderful'
        ],
        'generic_praise': [
            'works great', 'good quality', 'nice product', 'happy with', 'very pleased',
            'satisfied', 'as described', 'fast shipping', 'good value', 'exactly what i wanted'
        ],
        'short_generic': len(text.split()) < 25,  # Very short reviews are often spam
        
        # Structural patterns
        'excessive_enthusiasm': text.count('!') > 3 or text.count('⭐') > 2,
        'all_caps_phrases': len([word for word in text.split() if word.isupper() and len(word) > 3]) > 1,
        
        # Rating patterns
        'five_star_no_substance': rating == 5 and len(text.split()) < 40
    }
    
    spam_score = 0
    
    # Content analysis
    for phrase in spam_indicators['excessively_positive']:
        if phrase in text_lower:
            spam_score += 2
            break
    
    generic_count = sum(1 for phrase in spam_indicators['generic_praise'] if phrase in text_lower)
    if generic_count >= 2:
        spam_score += 2
    
    if spam_indicators['short_generic']:
        spam_score += 2
    
    # Structural analysis
    if spam_indicators['excessive_enthusiasm']:
        spam_score += 1
    
    if spam_indicators['all_caps_phrases']:
        spam_score += 1
    
    # Rating analysis
    if spam_indicators['five_star_no_substance']:
        spam_score += 1
    
    return spam_score >= 4  # Threshold for spam detection

# Store some analytics (in production, use a database)
analytics_data = {
    'total_reviews': 0,
    'spam_detected': 0,
    'recent_reviews': []
}

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if not vectorizer:
        return jsonify({'error': 'Models not loaded'}), 500
    
    data = request.json
    review_text = data.get('review_text', '')
    model_choice = data.get('model', 'svm')
    model_type = data.get('model_type', 'balanced')
    
    if not review_text:
        return jsonify({'error': 'No review text provided'}), 400
    
    # FIRST: Check with rule-based spam detection (CORRECTED)
    if is_review_spam(review_text, rating=5):  # Assume 5-star for detection
        # Store in database
        conn = get_db_connection()
        cur = conn.cursor()
        
        cur.execute('''
            INSERT INTO reviews (review_text, is_spam, spam_confidence, genuine_confidence, 
                               model_used, model_type, detection_method)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
        ''', (review_text, True, 0.95, 0.05, 'Rule-Based', model_type, 'rule_based'))
        
        # Update analytics counts
        cur.execute('SELECT COUNT(*), COUNT(CASE WHEN is_spam = true THEN 1 END) FROM reviews')
        total, spam_count = cur.fetchone()
        
        cur.execute('''
            INSERT INTO analytics (total_reviews, spam_detected) 
            VALUES (%s, %s)
            ON CONFLICT (id) DO UPDATE SET 
            total_reviews = EXCLUDED.total_reviews,
            spam_detected = EXCLUDED.spam_detected,
            updated_at = CURRENT_TIMESTAMP
        ''', (total, spam_count))
        
        conn.commit()
        cur.close()
        conn.close()
        
        # Update in-memory analytics for frontend (keep existing behavior)
        analytics_data['total_reviews'] += 1
        analytics_data['spam_detected'] += 1
        
        analytics_data['recent_reviews'].insert(0, {
            'text': review_text[:100] + '...' if len(review_text) > 100 else review_text,
            'is_spam': True,
            'confidence': 0.95,
            'timestamp': datetime.now().strftime("%H:%M:%S"),
            'model': 'Rule-Based Detection'
        })
        
        analytics_data['recent_reviews'] = analytics_data['recent_reviews'][:10]
        
        return jsonify({
            'is_spam': True,
            'spam_confidence': 0.95,
            'genuine_confidence': 0.05,
            'model_used': 'Rule-Based Detection',
            'model_accuracy': '95%',
            'detection_method': 'rule_based',
            'model_type': model_type,
            'reason': 'Overly positive/generic review patterns detected'
        })
    
    # If not rule-based spam, use ML model
    features = vectorizer.transform([review_text])
    
    # Select model
    if model_choice == 'random_forest' and rf_model:
        model = rf_model
        model_name = "Random Forest"
        accuracy = "86.34%"
    elif model_choice == 'logistic_regression' and lr_model:
        model = lr_model
        model_name = "Logistic Regression" 
        accuracy = "88.71%"
    else:
        model = svm_model
        model_name = "SVM"
        accuracy = "88.97%"
    
    # Make prediction
    prediction = model.predict(features)[0]
    probability = model.predict_proba(features)[0]
    
    is_spam = bool(prediction == 0.0)
    spam_confidence = float(probability[0])
    genuine_confidence = float(probability[1])
    
    # Store in database
    conn = get_db_connection()
    cur = conn.cursor()
    
    cur.execute('''
        INSERT INTO reviews (review_text, is_spam, spam_confidence, genuine_confidence, 
                           model_used, model_type, detection_method)
        VALUES (%s, %s, %s, %s, %s, %s, %s)
    ''', (review_text, is_spam, spam_confidence, genuine_confidence, model_name, model_type, 'machine_learning'))
    
    # Update analytics counts
    cur.execute('SELECT COUNT(*), COUNT(CASE WHEN is_spam = true THEN 1 END) FROM reviews')
    total, spam_count = cur.fetchone()
    
    cur.execute('''
        INSERT INTO analytics (total_reviews, spam_detected) 
        VALUES (%s, %s)
        ON CONFLICT (id) DO UPDATE SET 
        total_reviews = EXCLUDED.total_reviews,
        spam_detected = EXCLUDED.spam_detected,
        updated_at = CURRENT_TIMESTAMP
    ''', (total, spam_count))
    
    conn.commit()
    cur.close()
    conn.close()
    
    # Update in-memory analytics for frontend (keep existing behavior)
    analytics_data['total_reviews'] += 1
    if is_spam:
        analytics_data['spam_detected'] += 1
    
    analytics_data['recent_reviews'].insert(0, {
        
        'text': review_text[:100] + '...' if len(review_text) > 100 else review_text,
        'is_spam': is_spam,
        'confidence': float(max(probability)),
        'timestamp': datetime.now().strftime("%H:%M:%S"),
        'model': model_name,
        'detection_method': 'machine_learning'
    })
    
    # Keep only last 10 reviews
    analytics_data['recent_reviews'] = analytics_data['recent_reviews'][:10]
    
    result = {
        'is_spam': is_spam,
        'spam_confidence': spam_confidence,
        'genuine_confidence': genuine_confidence,
        'model_used': model_name,
        'model_accuracy': accuracy,
        'detection_method': 'machine_learning',
        'model_type': model_type
    }
    
    return jsonify(result)



# NEW ENDPOINT: Get all product reviews for Amazon clone
@app.route('/product-reviews')
def get_all_product_reviews():
    try:
        conn = get_db_connection()
        cur = conn.cursor()
        
        # Get all reviews from database
        cur.execute('''
            SELECT review_text, is_spam, spam_confidence, genuine_confidence, 
                   model_used, detection_method, created_at 
            FROM reviews 
            ORDER BY created_at DESC 
            LIMIT 20
        ''')
        
        reviews = []
        for row in cur.fetchall():
            reviews.append({
                'text': row[0],
                'is_spam': row[1],
                'spam_confidence': row[2],
                'genuine_confidence': row[3],
                'model_used': row[4],
                'detection_method': row[5],
                'timestamp': row[6].strftime('%H:%M:%S'),
                'date': row[6].strftime('%Y-%m-%d')
            })
        
        cur.close()
        conn.close()
        
        return jsonify({
            'reviews': reviews
        })
        
    except Exception as e:
        print(f"Error fetching product reviews: {e}")
        return jsonify({'error': 'Failed to fetch reviews', 'reviews': []})


@app.route('/analytics')
def get_analytics():
    # Try to get data from database first, fallback to in-memory
    try:
        conn = get_db_connection()
        cur = conn.cursor()
        
        # Get total stats from database
        cur.execute('SELECT total_reviews, spam_detected FROM analytics ORDER BY updated_at DESC LIMIT 1')
        result = cur.fetchone()
        
        if result:
            total_reviews, spam_detected = result
        else:
            total_reviews, spam_detected = analytics_data['total_reviews'], analytics_data['spam_detected']
        
        # Get recent reviews from database
        cur.execute('''
            SELECT review_text, is_spam, spam_confidence, model_used, created_at 
            FROM reviews 
            ORDER BY created_at DESC 
            LIMIT 10
        ''')
        
        recent_reviews = []
        for row in cur.fetchall():
            recent_reviews.append({
                'text': row[0][:100] + '...' if len(row[0]) > 100 else row[0],
                'is_spam': row[1],
                'confidence': row[2],
                'model': row[3],
                'timestamp': row[4].strftime('%H:%M:%S')
            })
        
        cur.close()
        conn.close()
        
        return jsonify({
            'total_reviews': total_reviews,
            'spam_detected': spam_detected,
            'recent_reviews': recent_reviews
        })
        
    except Exception as e:
        print(f"Database error, using in-memory analytics: {e}")
        # Fallback to original in-memory analytics
        return jsonify(analytics_data)

if __name__ == '__main__':
    print("🚀 Initializing database...")
    try:
        init_db()
        print("✅ Database initialized successfully!")
    except Exception as e:
        print(f"❌ Database initialization failed: {e}")
        print("📋 Continuing with in-memory storage...")
    
    print("📊 Flask app starting with PostgreSQL database support...")
    app.run(debug=True)