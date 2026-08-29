<script setup>
import { ref } from 'vue'

const props = defineProps({
  conversations: { type: Array, default: () => [] },
  currentId: { type: [Number, null], default: null }
})
const emit = defineEmits(['select', 'new', 'delete'])

// 删除确认弹窗状态
const delTarget = ref(null) // { id, title } | null

function preview(c) {
  return (c.first_message || c.title || '新对话').slice(0, 24)
}

function handleDelete(e, c) {
  e.stopPropagation()
  delTarget.value = { id: c.id, title: preview(c) }
}

function confirmDelete() {
  if (delTarget.value) emit('delete', delTarget.value.id)
  cancelDelete()
}

function cancelDelete() {
  delTarget.value = null
}
</script>

<template>
  <aside class="conv-list">
    <button class="conv-new" @click="emit('new')">+ 新对话</button>
    <div class="conv-items">
      <div
        v-for="c in conversations"
        :key="c.id"
        :class="['conv-item', { active: c.id === currentId }]"
        @click="emit('select', c)"
      >
        <div class="conv-body">
          <div class="conv-title">{{ preview(c) }}</div>
          <div class="conv-time" v-if="c.updated_at">{{ c.updated_at.replace('T', ' ').slice(0, 16) }}</div>
        </div>
        <button class="conv-del" title="删除对话" @click="handleDelete($event, c)">✕</button>
      </div>
      <p v-if="!conversations.length" class="conv-empty">暂无历史对话</p>
    </div>

    <!-- 自定义确认弹窗 -->
    <Teleport to="body">
      <div v-if="delTarget" class="dlg-overlay" @click.self="cancelDelete">
        <div class="dlg-box">
          <div class="dlg-icon">⚠</div>
          <div class="dlg-title">删除对话</div>
          <p class="dlg-msg">确定要删除「{{ delTarget.title }}」吗？删除后聊天记录将无法恢复。</p>
          <div class="dlg-actions">
            <button class="dlg-btn dlg-cancel" @click="cancelDelete">取消</button>
            <button class="dlg-btn dlg-danger" @click="confirmDelete">确认删除</button>
          </div>
        </div>
      </div>
    </Teleport>
  </aside>
</template>

<style scoped>
.conv-list {
  width: 220px;
  flex-shrink: 0;
  border-right: 1px solid var(--md-border, #e2e8f0);
  display: flex;
  flex-direction: column;
  background: var(--md-side, #f8fafc);
}
.conv-new {
  margin: 12px;
  padding: 10px;
  border: 1px dashed var(--md-primary, #4f46e5);
  color: var(--md-primary, #4f46e5);
  background: transparent;
  border-radius: 10px;
  cursor: pointer;
  font-size: 0.9rem;
  font-weight: 600;
}
.conv-new:hover {
  background: rgba(79, 70, 229, 0.06);
}
.conv-items {
  flex: 1;
  overflow-y: auto;
  padding: 0 8px 12px;
}
.conv-item {
  padding: 10px 12px;
  border-radius: 10px;
  cursor: pointer;
  margin-bottom: 4px;
  transition: background 0.15s;
  display: flex;
  align-items: center;
  gap: 4px;
}
.conv-item:hover {
  background: rgba(79, 70, 229, 0.06);
}
.conv-item:hover .conv-del {
  opacity: 1;
}
.conv-item.active {
  background: rgba(79, 70, 229, 0.12);
}
.conv-body {
  flex: 1;
  min-width: 0;
}
.conv-title {
  font-size: 0.88rem;
  color: var(--text, #1e293b);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.conv-time {
  font-size: 0.72rem;
  color: var(--text-muted, #94a3b8);
  margin-top: 2px;
}
.conv-empty {
  text-align: center;
  color: var(--text-muted, #94a3b8);
  font-size: 0.82rem;
  padding: 20px 0;
}
.conv-del {
  flex: 0 0 auto;
  width: 22px;
  height: 22px;
  border: none;
  border-radius: 6px;
  background: transparent;
  color: #94a3b8;
  font-size: 0.75rem;
  cursor: pointer;
  opacity: 0;
  transition: opacity 0.15s, background 0.15s, color 0.15s;
  display: flex;
  align-items: center;
  justify-content: center;
}
.conv-del:hover {
  background: #fee2e2;
  color: #dc2626;
}

/* 删除确认弹窗 */
.dlg-overlay {
  position: fixed;
  inset: 0;
  z-index: 9999;
  background: rgba(15, 23, 42, 0.45);
  display: flex;
  align-items: center;
  justify-content: center;
  animation: dlg-fade-in 0.15s ease-out;
}
.dlg-box {
  width: 360px;
  background: #fff;
  border-radius: 16px;
  padding: 28px 24px 20px;
  box-shadow: 0 20px 60px rgba(0, 0, 0, 0.18), 0 4px 12px rgba(0, 0, 0, 0.08);
  text-align: center;
  animation: dlg-pop-in 0.2s ease-out;
}
.dlg-icon {
  font-size: 1.8rem;
  margin-bottom: 8px;
}
.dlg-title {
  font-size: 1.05rem;
  font-weight: 600;
  color: #1e293b;
  margin-bottom: 6px;
}
.dlg-msg {
  font-size: 0.88rem;
  color: #64748b;
  line-height: 1.55;
  margin: 0 0 20px;
}
.dlg-actions {
  display: flex;
  gap: 10px;
  justify-content: center;
}
.dlg-btn {
  padding: 9px 20px;
  border-radius: 10px;
  font-size: 0.88rem;
  font-weight: 500;
  cursor: pointer;
  border: none;
  transition: all 0.15s;
}
.dlg-cancel {
  background: #f1f5f9;
  color: #475569;
}
.dlg-cancel:hover { background: #e2e8f0; }
.dlg-danger {
  background: #dc2626;
  color: #fff;
}
.dlg-danger:hover { background: #b91c1c; }
@keyframes dlg-fade-in {
  from { opacity: 0; }
  to   { opacity: 1; }
}
@keyframes dlg-pop-in {
  from { transform: scale(0.95) translateY(8px); opacity: 0; }
  to   { transform: scale(1) translateY(0); opacity: 1; }
}
@media (max-width: 680px) {
  .conv-list {
    width: 100%;
    border-right: none;
    border-bottom: 1px solid var(--md-border, #e2e8f0);
    max-height: 140px;
  }
}
</style>
