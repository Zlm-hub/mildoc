<script setup>
import { ref, nextTick } from 'vue'

const props = defineProps({
  disabled: { type: Boolean, default: false }
})
const emit = defineEmits(['send'])

const text = ref('')
const taRef = ref(null)

function autoResize() {
  const el = taRef.value
  if (!el) return
  el.style.height = 'auto'
  el.style.height = Math.min(el.scrollHeight, 120) + 'px'
}

function submit() {
  const v = text.value.trim()
  if (!v || props.disabled) return
  emit('send', v)
  text.value = ''
  nextTick(() => {
    if (taRef.value) taRef.value.style.height = 'auto'
  })
}

function onKey(e) {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault()
    submit()
  }
}
</script>

<template>
  <div class="md-composer">
    <textarea
      ref="taRef"
      v-model="text"
      class="md-input"
      rows="1"
      placeholder="输入您的问题，回车发送…"
      @input="autoResize"
      @keydown="onKey"
    ></textarea>
    <button
      class="md-send"
      :disabled="disabled || !text.trim()"
      @click="submit"
      aria-label="发送"
    >
      <svg viewBox="0 0 24 24" width="20" height="20">
        <path fill="currentColor" d="M3.4 20.4 21 12 3.4 3.6 3 10l12 2-12 2z" />
      </svg>
    </button>
  </div>
</template>

<style scoped>
.md-composer {
  display: flex;
  gap: 12px;
  align-items: flex-end;
  padding: 14px 18px;
  border-top: 1px solid var(--md-border);
  background: #fff;
}
.md-input {
  flex: 1;
  resize: none;
  border: 1px solid var(--md-border);
  border-radius: 16px;
  padding: 12px 16px;
  font-size: 15.5px;
  line-height: 1.55;
  max-height: 140px;
  outline: none;
  transition: border-color 0.15s;
}
.md-input:focus {
  border-color: var(--md-primary);
}
.md-send {
  flex: 0 0 auto;
  width: 44px;
  height: 44px;
  border: none;
  border-radius: 50%;
  background: var(--md-primary);
  color: #fff;
  display: flex;
  align-items: center;
  justify-content: center;
  transition: background 0.15s, transform 0.1s;
}
.md-send:hover:not(:disabled) {
  background: var(--md-primary-dark);
}
.md-send:active:not(:disabled) {
  transform: scale(0.94);
}
.md-send:disabled {
  background: #c7d2e6;
  cursor: not-allowed;
}
</style>
