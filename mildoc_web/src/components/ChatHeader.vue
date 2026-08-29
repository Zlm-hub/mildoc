<script setup>
const props = defineProps({
  ready: { type: Boolean, default: true },
  user: { type: Object, default: null }
})
const emit = defineEmits(['logout'])
</script>

<template>
  <header class="md-header">
    <div class="md-logo">
      <svg viewBox="0 0 24 24" width="22" height="22">
        <path
          fill="currentColor"
          d="M4 4h16a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2H9l-5 4V6a2 2 0 0 1 2-2Z"
        />
      </svg>
    </div>
    <div class="md-title">
      <div class="md-name">MilDoc 智能客服</div>
      <div class="md-sub">
        <span class="md-dot" :class="ready ? 'on' : 'off'"></span>
        {{ ready ? '在线 · 知识库答疑' : '服务未连接' }}
      </div>
    </div>
    <div class="md-actions">
      <a v-if="user && user.role === 'admin'" href="/files" class="md-back">返回管理后台</a>
      <span v-if="user" class="md-user">{{ user.nickname || user.username }}</span>
      <button class="md-logout" @click="emit('logout')">退出</button>
    </div>
  </header>
</template>

<style scoped>
.md-header {
  display: flex;
  align-items: center;
  gap: 12px;
  padding: 14px 16px;
  background: linear-gradient(135deg, #2f6df6 0%, #1f54d0 100%);
  color: #fff;
}
.md-logo {
  width: 40px;
  height: 40px;
  flex: 0 0 40px;
  border-radius: 12px;
  background: rgba(255, 255, 255, 0.18);
  display: flex;
  align-items: center;
  justify-content: center;
}
.md-title {
  display: flex;
  flex-direction: column;
  gap: 2px;
}
.md-name {
  font-size: 15.5px;
  font-weight: 600;
}
.md-sub {
  font-size: 12px;
  opacity: 0.9;
  display: flex;
  align-items: center;
  gap: 6px;
}
.md-dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: #7fffb0;
}
.md-dot.off {
  background: #ffb4b4;
}
.md-actions {
  margin-left: auto;
  display: flex;
  align-items: center;
  gap: 10px;
}
.md-user {
  font-size: 13px;
  opacity: 0.95;
  max-width: 120px;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.md-back {
  padding: 5px 12px;
  border: 1px solid rgba(255, 255, 255, 0.5);
  background: rgba(255, 255, 255, 0.12);
  color: #fff;
  border-radius: 8px;
  font-size: 13px;
  text-decoration: none;
  transition: background 0.15s;
}
.md-back:hover {
  background: rgba(255, 255, 255, 0.28);
}
.md-logout {
  padding: 5px 12px;
  border: 1px solid rgba(255, 255, 255, 0.5);
  background: transparent;
  color: #fff;
  border-radius: 8px;
  font-size: 13px;
  cursor: pointer;
  transition: background 0.15s;
}
.md-logout:hover {
  background: rgba(255, 255, 255, 0.18);
}
</style>
