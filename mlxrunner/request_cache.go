package mlxrunner

func (r *Runner) retainsRequestCache() bool {
	policy, ok := r.Model.(interface{ RetainRequestCache() bool })
	return !ok || policy.RetainRequestCache()
}

// releaseRequestCache frees the slot's generation history for models with
// independent requests. The next generation builds a new cache for that slot.
func (s *batchScheduler) releaseRequestCache(slot *batchSlot) bool {
	if s.r.retainsRequestCache() {
		return false
	}
	slot.cache.close()
	slot.cache = nil
	slot.targets = nil
	slot.speculation = nil
	return true
}
