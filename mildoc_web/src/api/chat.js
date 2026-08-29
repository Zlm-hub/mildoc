// 与后端通信的封装（JWT 鉴权，对接 admin 后端 /api/chat）
// FastAPI 无 cookie session：请求统一带 Authorization: Bearer <token>
const API_BASE = import.meta.env.VITE_API_BASE || ''

function authHeaders() {
  const token = localStorage.getItem('mildoc_token')
  const headers = { 'Content-Type': 'application/json' }
  if (token) headers['Authorization'] = 'Bearer ' + token
  return headers
}

export async function sendMessage(message, conversationId = null) {
  const body = { message }
  if (conversationId) body.conversation_id = conversationId
  const resp = await fetch(`${API_BASE}/api/chat`, {
    method: 'POST',
    headers: authHeaders(),
    body: JSON.stringify(body),
  })
  let data = null
  try {
    data = await resp.json()
  } catch (e) {
    /* 忽略解析错误，后续用状态码兜底 */
  }
  if (!resp.ok) {
    throw new Error((data && data.error) || `服务异常 (${resp.status})`)
  }
  return data
}

export async function checkHealth() {
  try {
    const token = localStorage.getItem('mildoc_token')
    const headers = token ? { 'Authorization': 'Bearer ' + token } : {}
    const resp = await fetch(`${API_BASE}/api/health`, { headers })
    return resp.ok
  } catch (e) {
    return false
  }
}

// 按 image_path 取图片 base64（图文混排：来源卡片内联展示该分片关联图片）
export async function fetchImage(imagePath) {
  const token = localStorage.getItem('mildoc_token')
  const headers = {}
  if (token) headers['Authorization'] = 'Bearer ' + token
  try {
    const resp = await fetch(`${API_BASE}/api/image?path=${encodeURIComponent(imagePath)}`, { headers })
    if (!resp.ok) return null
    const data = await resp.json()
    return data.data_b64 || null
  } catch (e) {
    return null
  }
}
