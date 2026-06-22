import https from 'https';

// Helper function to perform robust HTTPS requests
function secureFetch(url, options) {
  return new Promise((resolve, reject) => {
    const urlObj = new URL(url);
    const requestOptions = {
      method: options.method || 'POST',
      headers: options.headers || {},
      hostname: urlObj.hostname,
      path: urlObj.pathname + urlObj.search,
      port: 443,
      timeout: 20000, // 20s timeout
    };

    const req = https.request(requestOptions, (res) => {
      let rawData = '';
      res.on('data', (chunk) => {
        rawData += chunk;
      });
      res.on('end', () => {
        resolve({
          ok: res.statusCode >= 200 && res.statusCode < 300,
          status: res.statusCode,
          statusText: res.statusMessage,
          text: async () => rawData,
          json: async () => {
            try {
              return JSON.parse(rawData);
            } catch (e) {
              throw new Error('Failed to parse response JSON: ' + rawData);
            }
          },
        });
      });
    });

    req.on('timeout', () => {
      req.destroy();
      reject(new Error('Request timed out (20s)'));
    });

    req.on('error', (err) => {
      reject(err);
    });

    if (options.body) {
      req.write(options.body);
    }
    req.end();
  });
}

// Fallback models to try on the OpenAI-Compatible API
const MODELS_TO_TRY = [
  'Qwen/Qwen2.5-7B-Instruct',
  'meta-llama/Llama-3.2-3B-Instruct',
  'meta-llama/Llama-3.2-11B-Vision-Instruct'
];

async function tryChatCompletion(text, params, headers, modelIndex = 0) {
  if (modelIndex >= MODELS_TO_TRY.length) {
    throw new Error('All Hugging Face models failed or are unsupported.');
  }

  const model = MODELS_TO_TRY[modelIndex];
  console.log(`Attempting completion using Chat API with model: ${model}`);

  try {
    const response = await secureFetch(
      'https://router.huggingface.co/v1/chat/completions',
      {
        method: 'POST',
        headers: headers,
        body: JSON.stringify({
          model: model,
          messages: [
            {
              role: 'system',
              content: 'You are a text autocomplete engine. Complete the user\'s incomplete text. Continue the text naturally and write only the completion. Do not repeat the prompt. Do not write any conversational intro or outro. Just continue writing the text from where the user left off.'
            },
            {
              role: 'user',
              content: text
            }
          ],
          max_tokens: params.max_tokens,
          temperature: params.temperature,
          top_p: params.top_p
        })
      }
    );

    const textRes = await response.text();
    let resObj = {};
    try {
      resObj = JSON.parse(textRes);
    } catch (e) {}

    if (!response.ok) {
      const errMsg = resObj.error?.message || resObj.error || response.statusText;
      console.warn(`Model ${model} failed with status ${response.status}: ${JSON.stringify(errMsg)}`);

      // Try next model if this one is unsupported, not found, or returns rate limits / server issues
      if (
        response.status === 404 || 
        response.status === 400 || 
        response.status === 422 ||
        response.status >= 500
      ) {
        return await tryChatCompletion(text, params, headers, modelIndex + 1);
      }

      throw new Error(`HF Error (${model}): ${JSON.stringify(errMsg)}`);
    }

    // Parse standard OpenAI Chat Completion response
    let completionText = '';
    if (resObj.choices && resObj.choices.length > 0 && resObj.choices[0].message) {
      completionText = resObj.choices[0].message.content;
    } else {
      throw new Error(`Unexpected OpenAI format from ${model}`);
    }

    return {
      status: 200,
      completion: completionText,
      model: model
    };

  } catch (error) {
    console.error(`Error querying model ${model}:`, error.message);
    if (modelIndex + 1 < MODELS_TO_TRY.length) {
      return await tryChatCompletion(text, params, headers, modelIndex + 1);
    }
    throw error;
  }
}

export default async function handler(req, res) {
  // CORS Headers
  res.setHeader('Access-Control-Allow-Credentials', true);
  res.setHeader('Access-Control-Allow-Origin', '*');
  res.setHeader('Access-Control-Allow-Methods', 'GET,OPTIONS,PATCH,DELETE,POST,PUT');
  res.setHeader(
    'Access-Control-Allow-Headers',
    'X-CSRF-Token, X-Requested-With, Accept, Accept-Version, Content-Length, Content-MD5, Content-Type, Date, X-Api-Version'
  );

  if (req.method === 'OPTIONS') {
    res.status(200).end();
    return;
  }

  if (req.method !== 'POST') {
    return res.status(405).json({ error: 'Method Not Allowed' });
  }

  try {
    const { text, max_tokens, temperature, top_p } = req.body;

    if (!text || text.trim() === '') {
      return res.status(400).json({ error: 'Input text is required' });
    }

    const hfToken = process.env.HF_API_TOKEN;
    const headers = {
      'Content-Type': 'application/json',
    };
    if (hfToken) {
      headers['Authorization'] = `Bearer ${hfToken}`;
    }

    const params = {
      max_tokens: Number(max_tokens || 25),
      temperature: Number(temperature || 0.6),
      top_p: Number(top_p || 0.9)
    };

    const result = await tryChatCompletion(text, params, headers, 0);

    // Clean up output to keep it on the same line/sentence block (replicating app.py logic)
    const lines = result.completion.split('\n');
    const cleanCompletion = lines[0] || result.completion;

    // Return the completion along with the user's prompt prepended to match the autocomplete design
    const finalText = text + cleanCompletion;

    return res.status(200).json({ completion: finalText, model: result.model });
  } catch (error) {
    console.error('API Handler Error:', error);
    return res.status(500).json({ error: 'Internal Server Error: ' + error.message });
  }
}
