document.addEventListener('DOMContentLoaded', () => {
  // Elements
  const form = document.getElementById('autocomplete-form');
  const inputText = document.getElementById('input-text');
  const submitBtn = document.getElementById('submit-btn');
  const outputText = document.getElementById('output-text');
  const statusBadge = document.getElementById('status-badge');
  
  const maxTokensSlider = document.getElementById('max-tokens');
  const maxTokensVal = document.getElementById('max-tokens-val');
  const temperatureSlider = document.getElementById('temperature');
  const temperatureVal = document.getElementById('temperature-val');
  const topPSlider = document.getElementById('top-p');
  const topPVal = document.getElementById('top-p-val');
  
  const copyBtn = document.getElementById('copy-btn');
  const continueBtn = document.getElementById('continue-btn');

  // Slider value listeners
  maxTokensSlider.addEventListener('input', (e) => {
    maxTokensVal.textContent = e.target.value;
  });
  
  temperatureSlider.addEventListener('input', (e) => {
    temperatureVal.textContent = e.target.value;
  });
  
  topPSlider.addEventListener('input', (e) => {
    topPVal.textContent = e.target.value;
  });

  // Enable/Disable Actions helper
  function updateActionButtons() {
    const hasContent = outputText.textContent.trim().length > 0;
    copyBtn.disabled = !hasContent;
    continueBtn.disabled = !hasContent;
  }

  // Update Badge status
  function setStatus(state, message) {
    statusBadge.textContent = message;
    statusBadge.className = 'badge'; // reset
    if (state === 'success') statusBadge.classList.add('success');
    if (state === 'loading') statusBadge.classList.add('loading');
    if (state === 'error') statusBadge.classList.add('error');
  }

  // Fetch function with automatic retry on 503 (model loading)
  async function generateText(text, maxTokens, temp, topP, retryCount = 0) {
    try {
      const response = await fetch('/api/generate', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json'
        },
        body: JSON.stringify({
          text: text,
          max_tokens: parseInt(maxTokens),
          temperature: parseFloat(temp),
          top_p: parseFloat(topP)
        })
      });

      const data = await response.json();

      if (response.ok) {
        return data.completion;
      }

      // Handle model loading state (503 Service Unavailable)
      if (response.status === 503 && retryCount < 5) {
        const estimatedTime = data.estimated_time || 20;
        setStatus('loading', `Model booting (${Math.round(estimatedTime)}s left)...`);
        
        // Wait and try again
        await new Promise(resolve => setTimeout(resolve, Math.min(estimatedTime * 1000, 5000)));
        return await generateText(text, maxTokens, temp, topP, retryCount + 1);
      }

      throw new Error(data.error || 'Server error occurred');
    } catch (err) {
      throw err;
    }
  }

  // Form Submit Handler
  form.addEventListener('submit', async (e) => {
    e.preventDefault();
    const prompt = inputText.value.trim();
    if (!prompt) return;

    // Loading UI state
    form.classList.add('loading');
    inputText.disabled = true;
    submitBtn.disabled = true;
    maxTokensSlider.disabled = true;
    temperatureSlider.disabled = true;
    topPSlider.disabled = true;
    
    setStatus('loading', 'Generating...');
    outputText.textContent = '';
    updateActionButtons();

    try {
      const completion = await generateText(
        prompt,
        maxTokensSlider.value,
        temperatureSlider.value,
        topPSlider.value
      );
      
      outputText.textContent = completion;
      setStatus('success', 'Ready');
    } catch (error) {
      console.error(error);
      outputText.textContent = `Error: ${error.message}`;
      setStatus('error', 'Error');
    } finally {
      // Re-enable inputs
      form.classList.remove('loading');
      inputText.disabled = false;
      submitBtn.disabled = false;
      maxTokensSlider.disabled = false;
      temperatureSlider.disabled = false;
      topPSlider.disabled = false;
      updateActionButtons();
    }
  });

  // Also support submit on Cmd/Ctrl + Enter in textarea
  inputText.addEventListener('keydown', (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') {
      e.preventDefault();
      form.requestSubmit();
    }
  });

  // Copy Clipboard handler
  copyBtn.addEventListener('click', async () => {
    const textToCopy = outputText.textContent;
    if (!textToCopy) return;

    try {
      await navigator.clipboard.writeText(textToCopy);
      
      // Temporary UI Success state
      const originalText = copyBtn.querySelector('span:not(.btn-icon)').textContent;
      copyBtn.querySelector('span:not(.btn-icon)').textContent = 'Copied!';
      copyBtn.style.borderColor = 'var(--success)';
      
      setTimeout(() => {
        copyBtn.querySelector('span:not(.btn-icon)').textContent = originalText;
        copyBtn.style.borderColor = '';
      }, 2000);
    } catch (err) {
      console.error('Failed to copy: ', err);
    }
  });

  // Continue text: Append output back to input prompt
  continueBtn.addEventListener('click', () => {
    const resultText = outputText.textContent;
    if (!resultText) return;

    inputText.value = resultText;
    outputText.textContent = '';
    updateActionButtons();
    inputText.focus();
  });
});
