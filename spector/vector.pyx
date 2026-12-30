# distutils: language=c++
# cython: language_level=3, boundscheck=False, wraparound=False
import operator
import warnings
from collections.abc import Iterator, Mapping
from typing import Self

import numpy as np
import cython
from cython import Py_ssize_t, double, size_t, void
from cython.operator import dereference, postincrement
from libc.math cimport fabs, fmin, fmax, pow
from libcpp cimport bool
from libcpp.unordered_map cimport unordered_map
from libcpp.unordered_set cimport unordered_set


cdef inline double fneg(double x) noexcept nogil:
    return -x


cdef inline double fadd(double x, double y) noexcept nogil:
    return x + y


cdef inline double fsub(double x, double y) noexcept nogil:
    return x - y


cdef inline double fmul(double x, double y) noexcept nogil:
    return x * y


cdef inline double fdiv(double x, double y) noexcept nogil:
    return x / y


cdef inline bool flt(double x, double y) noexcept nogil:
    return x < y


cdef inline bool fgt(double x, double y) noexcept nogil:
    return x > y


def asiarray(keys):
    return np.asarray(keys).astype(np.intp, casting="safe", copy=False)


cdef indices asindices(keys):
    return keys if isinstance(keys, indices) else indices(keys)


def arggroupby(const Py_ssize_t[:] keys):
    """Generate unique keys with corresponding index arrays."""
    values: Py_ssize_t[:] = np.empty(keys.size, np.intp)
    size: Py_ssize_t = 0
    sizes: unordered_map[Py_ssize_t, Py_ssize_t]
    with nogil:
        for i in range(keys.shape[0]):
            postincrement(sizes[keys[i]])
        for p in sizes:
            sizes[p.first] = size
            size += p.second
        for i in range(keys.shape[0]):
            values[postincrement(sizes[keys[i]])] = i
    start = 0
    for p in sizes:
        yield p.first, values[start:p.second]
        start = p.second


cdef class indices:
    """A sparse boolean array, i.e., set of indices.

    Provides a memory efficient set interface, with optimized conversion between numpy arrays.

    Args:
        keys (Iterable): optional iterable of keys
    """
    data: unordered_set[Py_ssize_t]

    def __init__(self, keys=()):
        self.update(keys)

    def __repr__(self):
        return f"indices({np.array(self)})"

    def __len__(self):
        return self.data.size()

    def __contains__(self, key: Py_ssize_t):
        return self.data.count(key)

    def __iter__(self):
        return iter(self.data)

    cdef bool all(self, other: indices, count: size_t):
        with nogil:
            for k in self.data:
                if other.data.count(k) != count:
                    return False
        return True

    def __eq__(self, other):
        if not isinstance(other, indices):
            return False
        with nogil:
            result: bool = self.data == (<indices> other).data
        return result

    def __le__(self, other: indices):
        return len(self) <= len(other) and self.all(other, 1)

    def __lt__(self, other: indices):
        return len(self) < len(other) and self.all(other, 1)

    def isdisjoint(self, other: indices) -> bool:
        """Return whether two indices have a null intersection."""
        self, other = sorted([self, other], key=len)
        return self.all(other, 0)

    def add(self, key: Py_ssize_t) -> bool:
        """Add an index key."""
        return self.data.insert(key).second

    def discard(self, key: Py_ssize_t) -> size_t:
        """Remove an index key, if present."""
        return self.data.erase(key)

    def clear(self):
        """Remove all indices."""
        with nogil:
            self.data.clear()

    @cython.boundscheck(True)
    def __array__(self, dtype=np.intp, copy=None):
        """Return keys as numpy array."""
        result = np.empty(len(self), np.intp)
        arr: Py_ssize_t[:] = result
        i: Py_ssize_t = 0
        with nogil:
            for k in self.data:
                arr[postincrement(i)] = k
        return result[:i].astype(dtype, copy=False)

    cdef void resize(self, count: size_t) noexcept nogil:
        if count >= (self.data.bucket_count() * 2):
            self.data.reserve(count)

    cdef fromarray(self, const Py_ssize_t[:] keys):
        with nogil:
            self.resize(keys.shape[0])
            for i in range(keys.shape[0]):
                self.data.insert(keys[i])

    cdef fromvector(self, vec: vector):
        with nogil:
            self.resize(vec.data.size())
            for p in vec.data:
                self.data.insert(p.first)

    def update(self, other):
        """Update from indices, vector, array, or iterable."""
        if isinstance(other, indices):
            self |= other
        elif isinstance(other, vector):
            self.fromvector(other)
        elif hasattr(other, "__array__"):
            self.fromarray(asiarray(other))
        else:
            self.resize(operator.length_hint(other))
            for key in other:
                self.data.insert(key)

    def union(self, *others) -> Self:
        """Return the union of sets as a new set."""
        result = type(self)(self)
        for other in others:
            result.update(other)
        return result

    cdef select(self, const Py_ssize_t[:] keys):
        result = np.empty(keys.size, np.intp)
        arr: Py_ssize_t[:] = result
        i: Py_ssize_t = 0
        with nogil:
            for j in range(keys.shape[0]):
                if self.data.count(keys[j]):
                    arr[postincrement(i)] = keys[j]
        return result[:i]

    def intersection(self, *others) -> Self:
        """Return the intersection of sets as a new set."""
        result, *others = sorted((self,) + others, key=operator.length_hint)
        for other in others:
            if isinstance(other, indices):
                result = (<indices> other).select(asiarray(result))
            else:
                result = asindices(result).select(asiarray(other))
        return type(self)(result)

    def difference(self, *others) -> Self:
        """Return the difference of sets as a new set."""
        result: indices = type(self)(self)
        for other in others:
            result.difference_update(other)
        return result

    def difference_update(self, other):
        if hasattr(other, "__array__"):
            self -= asindices(other)
        else:
            for key in other:
                self.data.erase(<Py_ssize_t> key)

    def __ior__(self, other: indices):
        with nogil:
            if other.data.size() >= self.data.size() * 2:
                data = other.data
                for k in self.data:
                    data.insert(k)
                self.data.swap(data)
            else:
                for k in other.data:
                    self.data.insert(k)
        return self

    def __or__(self, other: indices):
        if len(self) < len(other):
            return type(self)(other).__ior__(self)
        return type(self)(self).__ior__(other)

    def __ixor__(self, other: indices):
        with nogil:
            if other.data.size() >= self.data.size() * 2:
                data = other.data
                for k in self.data:
                    pair = data.insert(k)
                    if not pair.second:
                        data.erase(pair.first)
                self.data.swap(data)
            else:
                for k in other.data:
                    pair = self.data.insert(k)
                    if not pair.second:
                        self.data.erase(pair.first)
        return self

    def __xor__(self, other: indices):
        if len(self) < len(other):
            return type(self)(other).__ixor__(self)
        return type(self)(self).__ixor__(other)

    cdef ifilter(self, other: indices, count: size_t):
        with nogil:
            it = self.data.begin()
            while it != self.data.end():
                if other.data.count(dereference(it)) == count:
                    postincrement(it)
                else:
                    it = self.data.erase(it)

    cdef indices filter(self, other: indices, count: size_t):
        result: indices = type(self)()
        with nogil:
            result.resize(self.data.size())
            for k in self.data:
                if other.data.count(k) == count:
                    result.data.insert(k)
        return result

    def __iand__(self, other: indices):
        if len(self) > len(other):
            self.data.swap(other.filter(self, 1).data)
        else:
            self.ifilter(other, 1)
        return self

    def __and__(self, other: indices):
        self, other = sorted([self, other], key=len)
        return self.filter(other, 1)

    def __isub__(self, other: indices):
        if len(self) > len(other):
            with nogil:
                for k in other.data:
                    self.data.erase(k)
        else:
            self.ifilter(other, 0)
        return self

    def __sub__(self, other: indices):
        if len(self) >= len(other) * 2:
            return type(self)(self).__isub__(other)
        return self.filter(other, 0)

    def __matmul__(self, other: indices):
        """Return binary dot product, i.e., intersection count."""
        self, other = sorted([self, other], key=len)
        total: size_t = 0
        with nogil:
            for k in self.data:
                total += <size_t> other.data.count(k)
        return total

    def dot(self, *others) -> int:
        """Return the intersection count of sets."""
        if not others:
            return len(self)
        if len(others) == 1 and isinstance(others[0], indices):
            return self @ others[0]
        return len(self.intersection(*others))

    @classmethod
    def fromdense(cls, values) -> Self:
        """Return indices from a dense array representation."""
        return cls(*np.nonzero(values))

    def todense(self, minlength=0, dtype=np.bool_) -> np.ndarray:
        """Return a dense array representation of indices."""
        return np.bincount(self, minlength=minlength).astype(dtype, copy=False)


cdef class vector:
    """A sparse array of index keys mapped to numeric values.

    Provides a memory efficient Counter interface, with optimized conversion between numpy arrays.

    Args:
        keys (Iterable[int]): optional iterable of keys
        values: optional scalar or iterable of values
    """
    data: unordered_map[Py_ssize_t, double]

    def __init__(self, keys=(), values=1.0):
        self.update(keys, values)

    def __repr__(self):
        keys, values = self.toarrays()
        return f"vector({keys}, {values})"

    def __len__(self):
        return self.data.size()

    def __getitem__(self, key):
        try:
            return self.get(key)
        except TypeError:
            return self.take(asiarray(key))

    def __setitem__(self, key, value: double):
        cdef const Py_ssize_t[:] arr = np.repeat(asiarray(key), 1)
        with nogil:
            for i in range(arr.shape[0]):
                self.data[arr[i]] = value

    def __delitem__(self, key):
        cdef const Py_ssize_t[:] arr = np.repeat(asiarray(key), 1)
        with nogil:
            for i in range(arr.shape[0]):
                self.data.erase(arr[i])

    def __contains__(self, key: Py_ssize_t):
        return self.data.count(key)

    def __iter__(self):
        for p in self.data:
            yield p.first

    cdef double get(self, key: Py_ssize_t) noexcept nogil:
        it = self.data.find(key)
        return dereference(it).second if it != self.data.end() else 0.0

    cdef take(self, const Py_ssize_t[:] keys):
        result = np.empty(keys.size, float)
        arr: double[:] = result
        with nogil:
            for i in range(keys.shape[0]):
                arr[i] = self.get(keys[i])
        return result

    def map(self, ufunc, *args, **kwargs) -> tuple:
        """Return parallel keys and values from applying function across vectors."""
        keys, values = self.toarrays()
        args = [(<vector> arg).take(keys) if isinstance(arg, vector) else arg for arg in args]
        return keys, ufunc(values, *args, **kwargs)

    def filter(self, ufunc, *args, **kwargs) -> tuple:
        """Return parallel keys and values where predicate is true.

        If `ufunc` return indices, then it inherently functions as `take`.
        """
        keys, values = self.toarrays()
        args = [(<vector> arg).take(keys) if isinstance(arg, vector) else arg for arg in args]
        mask = ufunc(values, *args, **kwargs)
        return keys[mask], values[mask]

    def equal(self, other: vector) -> bool:
        """Return whether vectors are equal as scalar bool; == is element-wise."""
        with nogil:
            result: bool = self.data == other.data
        return result

    def __eq__(self, value):
        return self.filter(np.equal, value)[0]

    def __ne__(self, value):
        return self.filter(np.not_equal, value)[0]

    def __lt__(self, value):
        return self.filter(np.less, value)[0]

    def __le__(self, value):
        return self.filter(np.less_equal, value)[0]

    def __gt__(self, value):
        return self.filter(np.greater, value)[0]

    def __ge__(self, value):
        return self.filter(np.greater_equal, value)[0]

    def items(self) -> Iterator:
        """Generate key and value pairs."""
        for p in self.data:
            yield p.first, p.second

    def clear(self):
        """Remove all items."""
        with nogil:
            self.data.clear()

    @cython.boundscheck(True)
    def toarrays(self) -> tuple:
        """Return keys and values as numpy arrays."""
        keys = np.empty(len(self), np.intp)
        values = np.empty(len(self), float)
        k: Py_ssize_t[:] = keys
        v: double[:] = values
        i: Py_ssize_t = 0
        with nogil:
            for p in self.data:
                k[i] = p.first
                v[postincrement(i)] = p.second
        return keys[:i], values[:i]

    @cython.boundscheck(True)
    def __array__(self, dtype=float, copy=None):
        """Return values as numpy array."""
        result = np.empty(len(self), float)
        arr: double[:] = result
        i: Py_ssize_t = 0
        with nogil:
            for p in self.data:
                arr[postincrement(i)] = p.second
        return result[:i].astype(dtype, copy=False)

    cdef void resize(self, count: size_t) noexcept nogil:
        if count >= (self.data.bucket_count() * 2):
            self.data.reserve(count)

    cdef fromarrays(self, const Py_ssize_t[:] keys, const double[:] values):
        with nogil:
            size: size_t = min(keys.shape[0], values.shape[0])
            self.resize(size)
            for i in range(size):
                self.data[keys[i]] = values[i]

    cdef fromindices(self, ind: indices, value: double):
        with nogil:
            self.resize(ind.data.size())
            for p in ind.data:
                self.data[p] += value

    def update(self, keys, values=1.0):
        """Update from vector, arrays, mapping, or keys with scalar."""
        if isinstance(keys, vector):
            self += keys
        elif isinstance(keys, indices):
            self.fromindices(keys, values)
        elif hasattr(keys, "__array__"):
            values = np.asarray(values, np.double)
            self.fromarrays(asiarray(keys), values.repeat(values.ndim or len(keys)))
        elif isinstance(keys, Mapping):
            self.resize(operator.length_hint(keys))
            for key in keys:
                self.data[key] += keys[key]
        else:
            self.resize(operator.length_hint(keys))
            for key in keys:
                self.data[key] += values

    cdef umap(self, double (*op)(double) noexcept nogil):
        result: vector = type(self)(self)
        with nogil:
            it = result.data.begin()
            while it != result.data.end():
                dereference(it).second = op(dereference(it).second)
                postincrement(it)
        return result

    @cython.boundscheck(True)
    cdef overwrite(self, const double[:] values):
        i: Py_ssize_t = 0
        with nogil:
            it = self.data.begin()
            while it != self.data.end():
                dereference(it).second = values[postincrement(i)]
                postincrement(it)

    def __neg__(self):
        return self.umap(fneg)

    def __abs__(self):
        return self.umap(fabs)

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        if inputs[0] is self and kwargs.get("out") is None:
            match method:
                case "__call__":
                    result: vector = type(self)(self)
                    _, values = result.map(ufunc, *inputs[1:], **kwargs)
                    result.overwrite(np.asarray(values, np.double))
                    return result
                case "reduce":
                    return float(ufunc.reduce(np.asarray(self), *inputs[1:], **kwargs))
        return NotImplemented

    def minimum(self, value) -> Self:
        warnings.warn("use `np.minimum` or `&` instead", DeprecationWarning)
        return np.minimum(self, value)

    def maximum(self, value) -> Self:
        warnings.warn("use `np.maximum` or `|` instead", DeprecationWarning)
        return np.maximum(self, value)

    cdef imap(self, double value, double (*op)(double, double) noexcept nogil):
        with nogil:
            it = self.data.begin()
            while it != self.data.end():
                dereference(it).second = op(dereference(it).second, value)
                postincrement(it)

    cdef ior(self, vector other, double (*op)(double, double) noexcept nogil):
        with nogil:
            if other.data.size() >= self.data.size() * 2:
                data = other.data
                for p in self.data:
                    pair = data.insert(p)
                    if not pair.second:
                        it = pair.first
                        dereference(it).second = op(p.second, dereference(it).second)
                self.data.swap(data)
            else:
                for p in other.data:
                    pair = self.data.insert(p)
                    if not pair.second:
                        it = pair.first
                        dereference(it).second = op(dereference(it).second, p.second)

    def __iadd__(self, value):
        if isinstance(value, vector):
            self.ior(value, fadd)
        else:
            self.imap(value, fadd)
        return self

    def __add__(self, value):
        if isinstance(value, vector) and len(self) < len(value):
            return type(self)(value).__iadd__(self)
        return type(self)(self).__iadd__(value)

    cdef rmap(self, double left, double (*op)(double, double) noexcept nogil):
        result: vector = type(self)(self)
        with nogil:
            it = result.data.begin()
            while it != result.data.end():
                dereference(it).second = op(left, dereference(it).second)
                postincrement(it)
        return result

    def __radd__(self, value):
        return self.rmap(value, fadd)

    def __isub__(self, value: double):
        return self.__iadd__(-value)

    def __sub__(self, value):
        return type(self)(self).__isub__(value)

    def __rsub__(self, value):
        return self.rmap(value, fsub)

    cdef iand(self, vector other, double (*op)(double, double) noexcept nogil):
        with nogil:
            it = self.data.begin()
            while it != self.data.end():
                oit = other.data.find(dereference(it).first)
                if oit != other.data.end():
                    dereference(it).second = op(dereference(it).second, dereference(oit).second)
                    postincrement(it)
                else:
                    it = self.data.erase(it)

    def __imul__(self, value):
        if not isinstance(value, vector):
            self.imap(value, fmul)
        elif len(self) > len(value):
            self.data.swap((<vector> value).and_(self, fmul).data)
        else:
            self.iand(value, fmul)
        return self

    cdef vector and_(self, vector other, double (*op)(double, double) noexcept nogil):
        result: vector = type(self)()
        with nogil:
            result.resize(min(self.data.size(), other.data.size()))
            for p in self.data:
                it = other.data.find(p.first)
                if it != other.data.end():
                    result.data[p.first] = op(p.second, dereference(it).second)
        return result

    def __mul__(self, value):
        if isinstance(value, vector):
            self, other = sorted([self, value], key=len)
            return (<vector> self).and_(other, fmul)
        return type(self)(self).__imul__(value)

    def __rmul__(self, value):
        return self.rmap(value, fmul)

    def __ior__(self, other: vector):
        self.ior(other, fmax)
        return self

    def __or__(self, other: vector):
        if len(self) < len(other):
            return type(self)(other).__ior__(self)
        return type(self)(self).__ior__(other)

    def __iand__(self, other: vector):
        if len(self) > len(other):
            self.data.swap(other.and_(self, fmin).data)
        else:
            self.iand(other, fmin)
        return self

    def __and__(self, other: vector):
        self, other = sorted([self, other], key=len)
        return self.and_(other, fmin)

    def __ixor__(self, other: vector):
        with nogil:
            if other.data.size() >= self.data.size() * 2:
                data = other.data
                for p in self.data:
                    pair = data.insert(p)
                    if not pair.second:
                        data.erase(pair.first)
                self.data.swap(data)
            else:
                for p in other.data:
                    pair = self.data.insert(p)
                    if not pair.second:
                        self.data.erase(pair.first)
        return self

    def __xor__(self, other: vector):
        if len(self) < len(other):
            return type(self)(other).__ixor__(self)
        return type(self)(self).__ixor__(other)

    def difference(self, *others) -> Self:
        """Provisional set difference; return vector without keys."""
        result: vector = type(self)(self)
        for other in others:
            result.difference_update(other)
        return result

    def difference_update(self, other):
        if hasattr(other, "__array__"):
            ind: indices = asindices(other)
            with nogil:
                if self.data.size() < ind.data.size():
                    it = self.data.begin()
                    while it != self.data.end():
                        if ind.data.count(dereference(it).first):
                            it = self.data.erase(it)
                        else:
                            postincrement(it)
                else:
                    for k in ind.data:
                        self.data.erase(k)
        else:
            for key in other:
                self.data.erase(<Py_ssize_t> key)

    def __matmul__(self, other: vector):
        """Return vector dot product."""
        self, other = sorted([self, other], key=len)
        total: double = 0.0
        with nogil:
            for p in self.data:
                total += p.second * other.get(p.first)
        return total

    def __itruediv__(self, value: double):
        return self.__imul__(1.0 / value)

    def __truediv__(self, value):
        return type(self)(self).__itruediv__(value)

    def __rtruediv__(self, value):
        return self.rmap(value, fdiv)

    def __ipow__(self, value: double):
        self.imap(value, pow)
        return self

    def __pow__(self, value, modulo):
        if modulo is not None:
            raise TypeError("pow() with modulo unsupported")
        return type(self)(self).__ipow__(value)

    def __rpow__(self, value, modulo):
        if modulo is not None:
            raise TypeError("pow() with modulo unsupported")
        return self.rmap(value, pow)

    @classmethod
    def fromdense(cls, values) -> Self:
        """Return vector from a dense array representation."""
        values = np.asarray(values, np.double)
        keys, = np.nonzero(values)
        return cls(keys, values[keys])

    def todense(self, minlength=0, dtype=float) -> np.ndarray:
        """Return a dense array representation of vector."""
        keys, values = self.toarrays()
        return np.bincount(keys, values, minlength).astype(dtype, copy=False)

    cdef double reduce(self, double (*op)(double, double) noexcept nogil, double initial):
        with nogil:
            for p in self.data:
                initial = op(initial, p.second)
        return initial

    def sum(self, initial=0.0, dtype=float, **kwargs) -> float:
        """Return sum of values."""
        return dtype(self.reduce(fadd, initial))

    cdef argcmp(self, bool (*cmp)(double, double) noexcept nogil):
        empty: bool = True
        with nogil:
            for p in self.data:
                if empty or cmp(p.second, value):
                    empty, key, value = False, p.first, p.second
        if empty:
            raise ValueError("min/max of an empty vector")
        return key, value

    def min(self, initial=None, **kwargs) -> double:
        """Return minimum value."""
        return self.argcmp(flt)[1] if initial is None else self.reduce(fmin, initial)

    def max(self, initial=None, **kwargs) -> double:
        """Return maximum value."""
        return self.argcmp(fgt)[1] if initial is None else self.reduce(fmax, initial)

    def argmin(self, **kwargs) -> Py_ssize_t:
        """Return key with minimum value."""
        return self.argcmp(flt)[0]

    def argmax(self, **kwargs) -> Py_ssize_t:
        """Return key with maximum value."""
        return self.argcmp(fgt)[0]

    def argpartition(self, kth, **kwargs) -> np.ndarray:
        """Return keys partitioned by values."""
        keys, values = self.toarrays()
        return keys[np.argpartition(values, kth, **kwargs)]

    def argsort(self, **kwargs) -> np.ndarray:
        """Return keys sorted by values."""
        keys, values = self.toarrays()
        return keys[np.argsort(values, **kwargs)]

    def nonzero(self):
        keys, values = self.toarrays()
        return (keys[np.nonzero(values)[0]],)
