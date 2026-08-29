// 用户认证（JWT 鉴权，对接 admin 后端 /api/auth/*）
// FastAPI 无 cookie session：登录成功存 token 到 localStorage，后续请求带 Authorization: Bearer
const API_BASE = import.meta.env.VITE_API_BASE || ''
const TOKEN_KEY = 'mildoc_token'

export function getToken() { return localStorage.getItem(TOKEN_KEY) }
export function setToken(t) { if (t) localStorage.setItem(TOKEN_KEY, t) }
export function clearToken() { localStorage.removeItem(TOKEN_KEY) }

async function authFetch(url, options = {}) {
  const headers = Object.assign({}, options.headers)
  const token = getToken()
  if (token) headers['Authorization'] = 'Bearer ' + token
  return fetch(`${API_BASE}${url}`, Object.assign({}, options, { headers }))
}

async function postJson(url, body) {
  const resp = await authFetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
  const data = await resp.json().catch(() => ({}))
  if (!resp.ok) throw new Error(data.error || `请求失败 (${resp.status})`)
  return data
}

async function getJson(url) {
  const resp = await authFetch(url)
  const data = await resp.json().catch(() => ({}))
  if (!resp.ok) throw new Error(data.error || `请求失败 (${resp.status})`)
  return data
}

export async function register(payload) {
  const data = await postJson('/api/auth/register', payload)
  if (data.token) setToken(data.token)
  return data
}

export async function login({ username, password }) {
  // 统一登录入口在 admin 页面（/login Tab=客户登录）；这里保留函数兼容
  const data = await postJson('/api/auth/login', { username, password })
  if (data.token) setToken(data.token)
  return data
}

export async function logout() {
  clearToken()
  return postJson('/api/auth/logout', {})
}

export async function me() {
  return getJson('/api/auth/me')
}

export async function listConversations() {
  return getJson('/api/conversations')
}

export async function getMessages(convId) {
  return getJson(`/api/conversations/${convId}/messages`)
}

export async function deleteConversation(convId) {
  const resp = await authFetch(`/api/conversations/${convId}`, { method: 'DELETE' })
  const data = await resp.json().catch(() => ({}))
  if (!resp.ok) throw new Error(data.error || `请求失败 (${resp.status})`)
  return data
}
