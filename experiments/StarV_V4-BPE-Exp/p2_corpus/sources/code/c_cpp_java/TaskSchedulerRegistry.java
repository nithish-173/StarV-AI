package org.starv.examples;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Deque;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;

public final class TaskSchedulerRegistry {
    public record TaskItem(String taskId, int priority, String state) {}

    private final Map<String, TaskItem> items = new HashMap<>();
    private final Deque<String> orderQueue = new ArrayDeque<>();

    public synchronized void registerTask(String taskId, int priority) {
        if (taskId == null || taskId.isBlank()) {
            throw new IllegalArgumentException("taskId cannot be blank");
        }
        if (priority < 1 || priority > 10) {
            throw new IllegalArgumentException("priority must be between 1 and 10");
        }
        TaskItem entry = new TaskItem(taskId.trim(), priority, "QUEUED");
        items.put(entry.taskId(), entry);
        orderQueue.addLast(entry.taskId());
    }

    public synchronized Optional<TaskItem> pollNextHighestPriority() {
        if (orderQueue.isEmpty()) {
            return Optional.empty();
        }
        String bestId = null;
        int bestPriority = -1;
        for (String id : orderQueue) {
            TaskItem current = items.get(id);
            if (current != null && "QUEUED".equals(current.state()) && current.priority() > bestPriority) {
                bestPriority = current.priority();
                bestId = id;
            }
        }
        if (bestId == null) {
            return Optional.empty();
        }
        orderQueue.remove(bestId);
        TaskItem prev = items.get(bestId);
        TaskItem running = new TaskItem(prev.taskId(), prev.priority(), "RUNNING");
        items.put(bestId, running);
        return Optional.of(running);
    }

    public synchronized List<TaskItem> listQueued() {
        List<TaskItem> result = new ArrayList<>();
        for (TaskItem item : items.values()) {
            if ("QUEUED".equals(item.state())) {
                result.add(item);
            }
        }
        return Collections.unmodifiableList(result);
    }
}
