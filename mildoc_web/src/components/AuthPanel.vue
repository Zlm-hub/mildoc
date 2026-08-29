<script setup>
import { ref } from 'vue'
import { login, register } from '../api/auth.js'

const emit = defineEmits(['authenticated'])

const mode = ref('login') // login | register
const username = ref('')
const password = ref('')
const nickname = ref('')
const email = ref('')
const error = ref('')
const busy = ref(false)

async function submit() {
  error.value = ''
  if (!username.value.trim() || !password.value) {
    error.value = '用户名和密码不能为空'
    return
  }
  busy.value = true
  try {
    let data
    if (mode.value === 'register') {
      data = await register({
        username: username.value.trim(),
        password: password.value,
        nickname: nickname.value.trim() || null,
        email: email.value.trim() || null
      })
    } else {
      data = await login({ username: username.value.trim(), password: password.value })
    }
    if (data.success) {
      emit('authenticated', data)
    } else {
      error.value = data.error || '操作失败'
    }
  } catch (e) {
    error.value = e.message || '网络错误'
  } finally {
    busy.value = false
  }
}

function switchMode(m) {
  mode.value = m
  error.value = ''
}
</script>

<template>
  <div class="auth-shell">
    <div class="auth-card">
      <h2 class="auth-title">MilDoc 智能客服</h2>
      <p class="auth-sub">{{ mode === 'login' ? '登录以继续您的对话' : '注册一个新账号' }}</p>

      <div class="auth-tabs">
        <button :class="['tab', { active: mode === 'login' }]" @click="switchMode('login')">登录</button>
        <button :class="['tab', { active: mode === 'register' }]" @click="switchMode('register')">注册</button>
      </div>

      <form class="auth-form" @submit.prevent="submit">
        <input v-model="username" class="auth-input" placeholder="用户名" autocomplete="username" />
        <input v-model="password" type="password" class="auth-input" placeholder="密码" autocomplete="current-password" />
        <template v-if="mode === 'register'">
          <input v-model="nickname" class="auth-input" placeholder="昵称（可选）" />
          <input v-model="email" class="auth-input" placeholder="邮箱（可选）" />
        </template>

        <p v-if="error" class="auth-error">{{ error }}</p>
        <button type="submit" class="auth-submit" :disabled="busy">
          {{ busy ? '处理中…' : (mode === 'login' ? '登录' : '注册并登录') }}
        </button>
      </form>
    </div>
  </div>
</template>

<style scoped>
.auth-shell {
  height: 100%;
  display: flex;
  justify-content: center;
  align-items: center;
  padding: 16px;
  background: #020617;
}
.auth-card {
  width: 100%;
  max-width: 380px;
  padding: 36px 32px;
  background: rgba(8, 14, 38, 0.85);
  border: 1px solid rgba(56, 189, 248, 0.15);
  border-radius: 18px;
  backdrop-filter: blur(20px);
  box-shadow: 0 30px 70px rgba(0, 0, 0, 0.5);
}
.auth-title {
  text-align: center;
  color: #f1f5f9;
  font-size: 1.5rem;
  font-weight: 800;
  margin: 0 0 6px;
}
.auth-sub {
  text-align: center;
  color: rgba(148, 163, 184, 0.8);
  font-size: 0.88rem;
  margin: 0 0 22px;
}
.auth-tabs {
  display: flex;
  gap: 8px;
  margin-bottom: 20px;
}
.tab {
  flex: 1;
  padding: 9px;
  border: 1px solid rgba(56, 189, 248, 0.2);
  background: transparent;
  color: rgba(148, 163, 184, 0.9);
  border-radius: 9px;
  cursor: pointer;
  font-size: 0.9rem;
  transition: all 0.2s;
}
.tab.active {
  background: linear-gradient(135deg, #0ea5e9, #3b82f6);
  color: #fff;
  border-color: transparent;
}
.auth-form {
  display: flex;
  flex-direction: column;
  gap: 12px;
}
.auth-input {
  padding: 12px 14px;
  border: 1.5px solid rgba(56, 189, 248, 0.18);
  border-radius: 10px;
  background: rgba(15, 23, 42, 0.5);
  color: #e2e8f0;
  font-size: 0.95rem;
  outline: none;
  transition: border-color 0.2s;
}
.auth-input:focus {
  border-color: rgba(56, 189, 248, 0.6);
}
.auth-input::placeholder {
  color: rgba(148, 163, 184, 0.5);
}
.auth-error {
  color: #fca5a5;
  font-size: 0.85rem;
  margin: 0;
  text-align: center;
}
.auth-submit {
  margin-top: 6px;
  padding: 12px;
  border: none;
  border-radius: 10px;
  background: linear-gradient(135deg, #0ea5e9, #3b82f6);
  color: #fff;
  font-size: 0.95rem;
  font-weight: 700;
  cursor: pointer;
  transition: transform 0.2s;
}
.auth-submit:hover {
  transform: translateY(-1px);
}
.auth-submit:disabled {
  opacity: 0.6;
  cursor: not-allowed;
}
</style>
