"""Get final public IDs from the in-process engine before it removes finished states."""


def public_ids(engine, ids):
    states = engine.output_processor.request_states
    result = []
    for key in ids:
        if key in states:
            result.append(states[key].external_req_id)
        else:
            # Older enqueue implementations return the external ID itself.
            (external,) = [
                s.external_req_id for s in states.values() if s.external_req_id == key
            ]
            result.append(external)
    assert len(set(result)) == len(ids)
    return result
