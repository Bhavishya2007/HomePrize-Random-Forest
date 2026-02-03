document.getElementById('predictionForm').addEventListener('submit', async function(e) {
    e.preventDefault();
    
    const button = this.querySelector('.btn-predict');
    button.disabled = true;
    button.classList.add('loading');
    button.textContent = 'Predicting...';
    
    // Hide previous results/errors
    document.getElementById('resultContainer').classList.add('hidden');
    document.getElementById('errorContainer').classList.add('hidden');
    
    try {
        const formData = {
            square_feet: document.getElementById('square_feet').value,
            bedrooms: document.getElementById('bedrooms').value,
            bathrooms: document.getElementById('bathrooms').value,
            age: document.getElementById('age').value,
            garage: document.getElementById('garage').value
        };
        
        const response = await fetch('/predict', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify(formData)
        });
        
        const data = await response.json();
        
        if (response.ok) {
            document.getElementById('predictedPrice').textContent = data.formatted_price;
            document.getElementById('resultContainer').classList.remove('hidden');
        } else {
            showError(data.error || 'An error occurred during prediction');
        }
    } catch (error) {
        showError('Failed to connect to the server. Please try again.');
        console.error('Error:', error);
    } finally {
        button.disabled = false;
        button.classList.remove('loading');
        button.textContent = 'Predict Price';
    }
});

function resetForm() {
    document.getElementById('predictionForm').reset();
    document.getElementById('resultContainer').classList.add('hidden');
    document.getElementById('errorContainer').classList.add('hidden');
    document.getElementById('square_feet').focus();
}

function showError(message) {
    document.getElementById('errorMessage').textContent = message;
    document.getElementById('errorContainer').classList.remove('hidden');
}

// Focus first input on page load
window.addEventListener('load', function() {
    document.getElementById('square_feet').focus();
});
