<script setup>
import { computed } from 'vue'
import MessageBubble from './MessageBubble.vue'

const props = defineProps({
  messages: { type: Array, required: true },
  suggestions: { type: Array, default: () => [] }
})
const emit = defineEmits(['suggest'])

// 仅在「只有欢迎语、尚无用户提问」时展示建议问题
const showSuggestions = computed(
  () => props.messages.length === 1 && props.messages[0].role === 'bot'
)

function pick(s) {
  emit('suggest', s)
}
</script>

<template>
  <div id="md-scroll" class="md-list">
    <div v-if="showSuggestions" class="md-suggest">
      <span class="md-suggest-hint">您可以这样问我：</span>
      <button
        v-for="s in suggestions"
        :key="s"
        class="md-chip"
        @click="pick(s)"
      >
        {{ s }}
      </button>
    </div>

    <MessageBubble v-for="m in messages" :key="m.id" :message="m" />

    <div class="md-list-bottom"></div>
  </div>
</template>

<style scoped>
.md-list {
  flex: 1;
  overflow-y: auto;
  padding: 18px 16px 8px;
  display: flex;
  flex-direction: column;
  gap: 14px;
  background: linear-gradient(180deg, #f7f9fc 0%, #ffffff 220px);
}
.md-suggest {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin-bottom: 4px;
}
.md-suggest-hint {
  width: 100%;
  font-size: 12px;
  color: var(--md-text-faint);
  margin-bottom: 2px;
}
.md-chip {
  border: 1px solid var(--md-border);
  background: #fff;
  color: var(--md-primary);
  font-size: 13px;
  padding: 8px 12px;
  border-radius: 999px;
  transition: all 0.15s ease;
}
.md-chip:hover {
  background: var(--md-primary-soft);
  border-color: var(--md-primary-soft);
}
.md-list-bottom {
  height: 4px;
}
</style>
