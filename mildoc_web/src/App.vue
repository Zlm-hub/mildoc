<script setup>
import { ref, reactive, nextTick, onMounted } from 'vue'
import ChatHeader from './components/ChatHeader.vue'
import MessageList from './components/MessageList.vue'
import Composer from './components/Composer.vue'
import ConversationList from './components/ConversationList.vue'
import { sendMessage, checkHealth } from './api/chat.js'
import { me, listConversations, getMessages, deleteConversation, logout } from './api/auth.js'

let uid = 0
const nextId = () => ++uid

const WELCOME = () => ({
  id: nextId(),
  role: 'bot',
  text: '您好，我是 MilDoc 智能客服，可以基于知识库为您解答问题。请输入您的疑问。'
})

const messages = ref([WELCOME()])
const busy = ref(false)
const serviceReady = ref(true)
const customer = ref(null)
const conversations = ref([])
const currentConvId = ref(null)
const authReady = ref(false)

function scrollToBottom() {
  nextTick(() => {
    const el = document.getElementById('md-scroll')
    if (el) el.scrollTop = el.scrollHeight
  })
}

onMounted(async () => {
  serviceReady.value = await checkHealth()
  try {
    const data = await me()
    if (data && data.success && (data.role === 'customer' || data.role === 'admin')) {
      // 客户用 customers 资料；管理员用 /api/auth/me 返回的展示对象（nickname=管理员）
      customer.value = data.customer || {
        username: data.username,
        nickname: data.role === 'admin' ? '管理员' : '',
        role: data.role,
      }
      conversations.value = data.conversations || []
    } else {
      window.location.href = '/login'
      return
    }
  } catch (e) {
    window.location.href = '/login'
    return
  }
  authReady.value = true
})

async function refreshConversations() {
  try {
    const data = await listConversations()
    if (data.success) conversations.value = data.conversations || []
  } catch (e) {
    /* 忽略 */
  }
}

async function selectConversation(c) {
  currentConvId.value = c.id
  try {
    const data = await getMessages(c.id)
    if (data.success) {
      messages.value = data.messages.map((m) => {
        // 历史消息 image_map 兜底：新消息后端会返回精确的 image_map；
        // 老消息（持久化时无 image_map）按 sources[].images 顺序构造近似 image_map，
        // 保证切换对话后 [图N] 占位符能渲染成图（编号顺序与原 LLM 引用可能有偏差，聊胜于无）。
        const image_map = m.image_map || buildImageMapFromSources(m.sources || [])
        return {
          id: nextId(),
          role: m.role === 'user' ? 'user' : 'bot',
          text: m.content,
          sources: m.sources || [],
          image_map,
        }
      })
      if (!messages.value.length) messages.value = [WELCOME()]
      scrollToBottom()
    }
  } catch (e) {
    messages.value.push({ id: nextId(), role: 'system', text: '加载历史失败：' + e.message })
  }
}

// 老消息兜底：按 source 出现顺序把每个 source 的 images 拼成 [图1] [图2] ...
function buildImageMapFromSources(sources) {
  const map = {}
  let n = 1
  for (const s of sources) {
    for (const im of s.images || []) {
      map[n++] = { image_path: im.image_path, content: im.content || '' }
    }
  }
  return map
}

async function newChat() {
  currentConvId.value = null
  messages.value = [WELCOME()]
}

async function handleDeleteConversation(convId) {
  try {
    await deleteConversation(convId)
    conversations.value = conversations.value.filter(c => c.id !== convId)
    if (currentConvId.value === convId) {
      currentConvId.value = null
      messages.value = [WELCOME()]
    }
  } catch (e) {
    messages.value.push({ id: nextId(), role: 'system', text: '删除失败：' + e.message })
  }
}

async function handleLogout() {
  try { await logout() } catch (_) { /* ignore */ }
  window.location.href = '/login'
}

async function handleSend(text) {
  if (busy.value) return
  busy.value = true

  messages.value.push({ id: nextId(), role: 'user', text })
  const typing = reactive({ id: nextId(), role: 'bot', typing: true })
  messages.value.push(typing)
  scrollToBottom()

  try {
    const data = await sendMessage(text, currentConvId.value)
    typing.typing = false
    typing.text = data.answer || '抱歉，暂未获取到回答，请稍后重试。'
    typing.error = false
    typing.sources = data.sources || []
    typing.image_map = data.image_map || {}
    if (data.conversation_id) currentConvId.value = data.conversation_id
    if (!data.success && data.error) {
      messages.value.push({ id: nextId(), role: 'system', text: data.error })
    }
    await refreshConversations()
  } catch (e) {
    typing.typing = false
    typing.text = e.message || '服务暂时不可用，请检查后端是否启动。'
    typing.error = true
  } finally {
    busy.value = false
    scrollToBottom()
  }
}
</script>

<template>
  <div v-if="authReady" class="md-shell">
    <div class="md-frame">
      <ChatHeader :ready="serviceReady" :user="customer" @logout="handleLogout" />
      <div class="md-body">
        <ConversationList
          :conversations="conversations"
          :current-id="currentConvId"
          @select="selectConversation"
          @new="newChat"
          @delete="handleDeleteConversation"
        />
        <div class="md-chat">
          <MessageList :messages="messages" :suggestions="[]" @suggest="handleSend" />
          <Composer :disabled="busy" @send="handleSend" />
        </div>
      </div>
    </div>
  </div>
  <div v-else class="md-loading">正在加载...</div>
</template>

<style scoped>
.md-shell {
  height: 100%;
  display: flex;
  justify-content: center;
  align-items: center;
  padding: 16px;
}
.md-frame {
  width: 100%;
  max-width: 1280px;
  height: 100%;
  display: flex;
  flex-direction: column;
  background: var(--md-card);
  border: 1px solid var(--md-border);
  border-radius: 20px;
  overflow: hidden;
  box-shadow: var(--md-shadow);
}
.md-body {
  flex: 1;
  display: flex;
  min-height: 0;
}
.md-chat {
  flex: 1;
  display: flex;
  flex-direction: column;
  min-width: 0;
}
.md-loading {
  height: 100%;
  display: flex;
  align-items: center;
  justify-content: center;
  color: var(--md-muted, #94a3b8);
  font-size: 0.95rem;
}
@media (max-width: 680px) {
  .md-shell { padding: 0; }
  .md-frame {
    max-width: none;
    height: 100%;
    border-radius: 0;
    border: none;
  }
  .md-body { flex-direction: column; }
}
</style>
